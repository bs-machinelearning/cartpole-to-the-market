"""Re-score the honest agents and buy and hold on Stooq prices. Owner: Eval.

From the repo root:

    uv run --locked python "3. Honest Evaluation/run_stooq_rescore.py"

Protocol, Metrics (Stooq re-scoring check): the saved positions are scored on Stooq closes
instead of Yahoo's, on the dates both sources share, with no retraining. It is an evaluation
variant fixed in advance: not a trial, never used to choose, and nothing is written to the
run log. Writes results/honest_stooq_rescore.md and results/honest_stooq_rescore.json.

Shared dates. A day is scored only if every ETF has a one-session return in both sources:
  - Data's SPY file from Stooq starts on 4 January 2010, so the first shared return is
    5 January 2010 (the test period starts on 1 July 2009);
  - Stooq has no 17 February 2011, so the returns ending on 17 and 18 February 2011 are left
    out. No price is filled in.
Yahoo is scored again on the same days, so the two sources are compared like for like.
Positions, costs and the T-bill rate are the saved ones; betas are measured again on each set
of prices and days.

Checks before scoring: every price file has its recorded SHA-256 (line endings aside); the same formula on Yahoo
prices reproduces every saved daily return; Yahoo on the full period reproduces
results/honest_dsr.json.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from Reference.evaluation import honest_results as hr  # noqa: E402
from Reference.evaluation import metrics  # noqa: E402
from Reference.evaluation.market_config import load_market_config  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_MD = REPO_ROOT / "results" / "honest_stooq_rescore.md"
OUT_JSON = REPO_ROOT / "results" / "honest_stooq_rescore.json"
DSR_JSON = REPO_ROOT / "results" / "honest_dsr.json"
STOOQ = {  # file and the SHA-256 recorded in Data's cross-check summaries
    "SPY": ("SPY_crosscheck/inputs/spy_us_d.csv", "8d7748a3dc6c4fd510416f1c19119845ad071cc45158cfa5de0a649ef8f95ff5"),
    "TLT": ("stooq_inputs/TLT_stooq.csv", "79b691584b2846ba1a61b3f1b0abd731a987cff0e22e2fe57a6b989ac459c74f"),
    "GLD": ("stooq_inputs/GLD_stooq.csv", "15e3da894faf7834e6077213364b1c9cf747aa896106ed0e3850dcbaaa243fb7"),
    "DBC": ("stooq_inputs/DBC_stooq.csv", "31612724849e5e44996f7a0fa94efb2a94698889d7a6a98d96a8ed1cb0f2e720"),
}
VARIANTS = ("Yahoo, full period", "Yahoo, shared dates", "Stooq, shared dates")


def log_returns(prices):
    """One-session log returns; missing where either close is missing."""
    logs = np.log(prices)
    return logs - logs.shift(1)


def recorded_sha256(path):
    """SHA-256 with Windows line endings: the hashes were recorded on Windows, git stores plain ones."""
    text = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(text.replace(b"\n", b"\r\n")).hexdigest()


def stooq_prices(sessions):
    closes = {}
    for etf, (name, expected) in STOOQ.items():
        path = HERE / name
        if recorded_sha256(path) != expected:
            raise ValueError(f"{path.name}: not the file Data cross-checked (SHA-256 differs)")
        closes[etf] = pd.read_csv(path, index_col="Date", parse_dates=True)["Close"].reindex(sessions)
    return pd.DataFrame(closes)


def rescored(table, returns):
    """{etf: daily simple returns of the saved positions on ``returns``}, after the saved costs."""
    rf = table["risk_free"].to_numpy(dtype=float)
    out = {}
    for etf in hr.ETFS:
        pos = table[f"{etf}_position"].to_numpy(dtype=float)
        net = pos * returns[etf].to_numpy(dtype=float) - table[f"{etf}_cost"].to_numpy(dtype=float)
        out[etf] = metrics.sleeve_simple_returns(net, pos, rf)
    return out


def score(tables, buy_hold, returns, days):
    """Protocol measures of the pooled sleeves of ``tables`` on ``days``."""
    rf = buy_hold.loc[days, "risk_free"].to_numpy(dtype=float)
    bench = rescored(buy_hold.loc[days], returns.loc[days])
    sleeves, benches = [], []
    for t in tables:
        s = rescored(t.loc[days], returns.loc[days])
        sleeves += [s[e] for e in hr.ETFS]
        benches += [bench[e] for e in hr.ETFS]
    out = metrics.summary(metrics.portfolio_returns(sleeves), rf, sleeves=sleeves, sleeve_benchmarks=benches)
    alpha = metrics.portfolio_alpha_series(sleeves, benches, rf)
    out["alpha_annual_display"] = float(alpha.mean() * metrics.TRADING_DAYS)
    out["alpha_sharpe_ci95_low"], out["alpha_sharpe_ci95_high"] = metrics.sharpe_interval(alpha)
    return out


def evaluate():
    config = load_market_config()  # checks the Yahoo file's SHA-256
    yahoo = pd.read_csv(REPO_ROOT / config["data"]["prices"], index_col="Date", parse_dates=True)[hr.ETFS]
    rows = hr.read_log()
    hashes = {f"{n}_sha256": config["data"][f"{n}_sha256"] for n in ("prices", "risk_free_quotes")}
    buy_hold = hr.read_daily(hr.baseline_row(rows, "buy_hold", cost_bps=config["cost_bps"], hashes=hashes)["returns_path"])
    test_days = buy_hold.index
    y_ret, s_ret = log_returns(yahoo).loc[test_days], log_returns(stooq_prices(yahoo.index)).loc[test_days]
    shared = test_days[s_ret.notna().all(axis=1) & y_ret.notna().all(axis=1)]
    left_out = test_days.difference(shared)
    settings = {"Yahoo, full period": (y_ret, test_days), "Yahoo, shared dates": (y_ret, shared),
                "Stooq, shared dates": (s_ret, shared)}

    def reproduces(table, label):
        ours = rescored(table, y_ret)
        for etf in hr.ETFS:
            worst = np.abs(ours[etf] - table[f"{etf}_return"].to_numpy(dtype=float)).max()
            if worst > 1e-12:
                raise ValueError(f"{label}, {etf}: Yahoo prices do not reproduce the saved returns (off by {worst})")

    reproduces(buy_hold, "buy and hold")
    checked = json.loads(DSR_JSON.read_text(encoding="utf-8"))["configs"]
    family = hr.search_family(rows)
    names = hr.config_names(list(family))
    agents = {}
    for key in sorted(family, key=lambda k: k[1], reverse=True):  # PPO, DQN
        name = names[key]
        if dict(zip(hr.SETTINGS, key[3:]))["prices_sha256"] != hashes["prices_sha256"]:
            raise ValueError(f"{name}: not trained on the frozen prices")
        status, seed_rows, notes = hr.classify(family[key], test_days)
        if status != "complete":
            raise ValueError(f"{name} is {status}: {notes}")
        tables = {seed: hr.read_daily(r["returns_path"]) for seed, r in seed_rows.items()}
        for seed, t in tables.items():
            reproduces(t, f"{name} seed {seed}")
        agents[name] = {}
        for v, (ret, days) in settings.items():
            pooled = score(list(tables.values()), buy_hold, ret, days)
            seeds = {seed: score([t], buy_hold, ret, days) for seed, t in tables.items()}
            agents[name][v] = {"pooled": pooled, "seed_alpha_sharpe_daily": {s: x["alpha_sharpe_daily"] for s, x in seeds.items()}}
        for k in ("sharpe_daily", "alpha_sharpe_daily", "alpha_annual_display", "annual_return", "max_drawdown"):
            if not np.isclose(agents[name][VARIANTS[0]]["pooled"][k], checked[name][k], rtol=0, atol=1e-10):
                raise ValueError(f"{name}: {k} on Yahoo differs from {DSR_JSON.name}")

    bh, per_etf = {}, {}
    for v, (ret, days) in settings.items():
        sleeves = rescored(buy_hold.loc[days], ret.loc[days])
        rf = buy_hold.loc[days, "risk_free"].to_numpy(dtype=float)
        bh[v] = metrics.summary(metrics.portfolio_returns(list(sleeves.values())), rf)
        per_etf[v] = {e: metrics.annual_return(s) for e, s in sleeves.items()}
    gap = (s_ret - y_ret).loc[shared]
    return {
        "shared_days": len(shared), "test_days": len(test_days),
        "first_shared_day": str(shared[0].date()), "last_shared_day": str(shared[-1].date()),
        "days_left_out_after_first_shared_day": [str(d.date()) for d in left_out if d > shared[0]],
        "agents": agents, "buy_and_hold": bh, "buy_and_hold_annual_return_by_etf": per_etf,
        "return_correlation_by_etf": {e: float(s_ret.loc[shared, e].corr(y_ret.loc[shared, e])) for e in hr.ETFS},
        "largest_daily_gap_by_etf": {e: {"bps": float(1e4 * gap[e].abs().max()), "day": str(gap[e].abs().idxmax().date())}
                                     for e in hr.ETFS},
    }


def render(res):
    def pct(x):
        return f"{x:.2%}".replace("-", "−")

    def num(x):
        return f"{x:.4f}".replace("-", "−")

    out = ", ".join(res["days_left_out_after_first_shared_day"])
    lines = ["# Honest results re-scored on Stooq prices", "",
             "Generated by `3. Honest Evaluation/run_stooq_rescore.py`. The saved positions are scored on Stooq closes, with no "
             "retraining, after 2 bps costs. An evaluation variant fixed in advance: not a trial and never used to choose.", "",
             f"Shared dates: {res['shared_days']:,} of the {res['test_days']:,} test days, from {res['first_shared_day']} to "
             f"{res['last_shared_day']}. The Stooq file for SPY starts on 2010-01-04, and Stooq has no 2011-02-17, so {out} are "
             "left out as well. Yahoo is scored again on the same days, so only the last two rows of each block differ by source alone.", "",
             "| Strategy | Prices and days | Daily Sharpe | Alpha Sharpe (daily) [95% CI] | Alpha per year | Return per year | "
             "Max drawdown | Seeds with positive alpha |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, by_v in res["agents"].items():
        for v in VARIANTS:
            p, seeds = by_v[v]["pooled"], by_v[v]["seed_alpha_sharpe_daily"].values()
            lines.append(f"| {name.split(' ')[0]} | {v} | {num(p['sharpe_daily'])} | {num(p['alpha_sharpe_daily'])} "
                         f"[{num(p['alpha_sharpe_ci95_low'])}, {num(p['alpha_sharpe_ci95_high'])}] | {pct(p['alpha_annual_display'])} | "
                         f"{pct(p['annual_return'])} | {p['max_drawdown']:.1%} | {sum(x > 0 for x in seeds)} of {len(seeds)} |")
    for v in VARIANTS:
        p = res["buy_and_hold"][v]
        lines.append(f"| Buy and hold | {v} | {num(p['sharpe_daily'])} | n/a | n/a | {pct(p['annual_return'])} | {p['max_drawdown']:.1%} | n/a |")
    lines += ["", "## How close the two sources are (shared dates)", "",
              "| ETF | Correlation of daily returns | Largest daily gap | Buy and hold per year, Yahoo | Buy and hold per year, Stooq |",
              "|---|---:|---:|---:|---:|"]
    for e in hr.ETFS:
        g = res["largest_daily_gap_by_etf"][e]
        lines.append(f"| {e} | {res['return_correlation_by_etf'][e]:.5f} | {g['bps']:.0f} bps ({g['day']}) | "
                     f"{pct(res['buy_and_hold_annual_return_by_etf'][VARIANTS[1]][e])} | {pct(res['buy_and_hold_annual_return_by_etf'][VARIANTS[2]][e])} |")
    return "\n".join(lines) + "\n"


def main():
    res = evaluate()
    text = render(res)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
