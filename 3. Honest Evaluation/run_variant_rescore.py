"""Re-score the honest agents under the protocol's other evaluation variants. Owner: Eval.

From the repo root:

    uv run --locked python "3. Honest Evaluation/run_variant_rescore.py"

The saved positions are scored again with no retraining (protocol, Metrics):
  - cost sweep: 0, 1, 2, 5, 10 and 20 bps per position change, for the agents and buy and hold;
  - one-day delay: every trade is executed one day later, for the agents and buy and hold, so
    everyone is flat on the first test day;
  - long/short view: position 2p - 1, short wherever the agent was flat, at twice the cost per
    change. A short position earns the T-bill rate on its cash and on the sale proceeds and pays
    no borrowing fee. The first position is entered from flat, so it costs one change.
Always flat never trades, so it is the same in every variant (its excess return is 0).

These are evaluation variants fixed in advance: not trials, never used to choose, never evidence
of an edge, and nothing is written to the run log. Writes results/honest_variant_rescore.md and
results/honest_variant_rescore.json.

Checks before scoring: at 2 bps the formulas reproduce every saved daily return and cost, and
the pooled numbers in results/honest_dsr.json.
"""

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

OUT_MD = REPO_ROOT / "results" / "honest_variant_rescore.md"
OUT_JSON = REPO_ROOT / "results" / "honest_variant_rescore.json"
DSR_JSON = REPO_ROOT / "results" / "honest_dsr.json"
SWEEP_BPS = (0, 1, 2, 5, 10, 20)
BASE_BPS = 2
BASE, DELAY, LONG_SHORT = f"{BASE_BPS} bps", "One-day delay, 2 bps", "Long/short view, 2 bps"


def costs_paid(position, bps):
    """Cost per day in log units: ``bps`` per unit of position changed, starting from flat."""
    return bps / 1e4 * np.abs(np.diff(np.concatenate([[0.0], position])))


def sleeve_returns(position, asset_log_returns, rf, bps):
    """Daily simple returns of a position in [-1, 1], after costs, with cash interest.

    For 0 and 1 this is the protocol's R = exp(r) - 1 + (1 - pos) x rf, with r the
    environment's net log return.
    """
    gross = 1.0 + position * np.expm1(asset_log_returns)
    return gross * np.exp(-costs_paid(position, bps)) - 1.0 + (1.0 - position) * rf


def delayed(position):
    """The same positions held one day later; flat on the first day."""
    return np.concatenate([[0.0], position[:-1]])


def block_bootstrap_interval(x, *, block=21, draws=10_000, seed=0):
    """95% interval for the yearly mean of a daily series: moving blocks of 21 sessions, as in the protocol's
    break-it bootstrap."""
    rng = np.random.default_rng(seed)
    n, offsets = x.size, np.arange(block)
    means = np.empty(draws)
    for i in range(draws):
        starts = rng.integers(0, n - block + 1, size=-(-n // block))
        means[i] = x[(starts[:, None] + offsets).ravel()[:n]].mean()
    low, high = np.percentile(means * metrics.TRADING_DAYS, [2.5, 97.5])
    return float(low), float(high)


def positions_of(table):
    return {e: table[f"{e}_position"].to_numpy(dtype=float) for e in hr.ETFS}


def pooled_sleeves(agent_positions, bench_positions, market, rf, bps):
    """(positions, returns, buy-and-hold returns) of every ETF x seed sleeve, in the same order."""
    bench = {e: sleeve_returns(bench_positions[e], market[e], rf, bps) for e in hr.ETFS}
    flat_list = [(p[e], e) for p in agent_positions for e in hr.ETFS]
    sleeves = [sleeve_returns(pos, market[e], rf, bps) for pos, e in flat_list]
    return [pos for pos, _ in flat_list], sleeves, [bench[e] for _, e in flat_list]


def score(agent_positions, bench_positions, market, rf, bps):
    """Protocol measures of the pooled sleeves. ``agent_positions``: one {etf: position} per seed."""
    positions, sleeves, benches = pooled_sleeves(agent_positions, bench_positions, market, rf, bps)
    out = metrics.summary(metrics.portfolio_returns(sleeves), rf, sleeves=sleeves, sleeve_benchmarks=benches)
    alpha = metrics.portfolio_alpha_series(sleeves, benches, rf)
    out["alpha_annual_display"] = float(alpha.mean() * metrics.TRADING_DAYS)
    out["alpha_sharpe_ci95_low"], out["alpha_sharpe_ci95_high"] = metrics.sharpe_interval(alpha)
    out["annual_costs"] = float(np.mean([metrics.annual_costs(costs_paid(pos, bps)) for pos in positions]))
    return out


def evaluate():
    config = load_market_config()
    if config["cost_bps"] != BASE_BPS:
        raise ValueError(f"the frozen cost is {config['cost_bps']} bps, not {BASE_BPS}")
    prices = pd.read_csv(REPO_ROOT / config["data"]["prices"], index_col="Date", parse_dates=True)[hr.ETFS]
    rows = hr.read_log()
    hashes = {f"{n}_sha256": config["data"][f"{n}_sha256"] for n in ("prices", "risk_free_quotes")}
    buy_hold = hr.read_daily(hr.baseline_row(rows, "buy_hold", cost_bps=BASE_BPS, hashes=hashes)["returns_path"])
    days = buy_hold.index
    rf = buy_hold["risk_free"].to_numpy(dtype=float)
    logs = np.log(prices)
    market = {e: (logs[e] - logs[e].shift(1)).loc[days].to_numpy(dtype=float) for e in hr.ETFS}

    def reproduces(table, label):
        for e, pos in positions_of(table).items():
            for what, ours in (("return", sleeve_returns(pos, market[e], rf, BASE_BPS)), ("cost", costs_paid(pos, BASE_BPS))):
                worst = np.abs(ours - table[f"{e}_{what}"].to_numpy(dtype=float)).max()
                if worst > 1e-12:
                    raise ValueError(f"{label}, {e}: the saved {what}s are not reproduced (off by {worst})")

    reproduces(buy_hold, "buy and hold")
    hold = positions_of(buy_hold)
    hold_late = {e: delayed(p) for e, p in hold.items()}
    checked = json.loads(DSR_JSON.read_text(encoding="utf-8"))["configs"]
    family = hr.search_family(rows)
    names = hr.config_names(list(family))
    agents, delay_effect = {}, {}
    for key in sorted(family, key=lambda k: k[1], reverse=True):  # PPO, DQN
        name = names[key]
        settings = dict(zip(hr.SETTINGS, key[3:]))
        if settings["cost_bps"] != BASE_BPS or any(settings[h] != v for h, v in hashes.items()):
            raise ValueError(f"{name}: not a run on the frozen cost and data")
        status, seed_rows, notes = hr.classify(family[key], days)
        if status != "complete":
            raise ValueError(f"{name} is {status}: {notes}")
        saved = []
        for seed, r in seed_rows.items():
            table = hr.read_daily(r["returns_path"])
            reproduces(table, f"{name} seed {seed}")
            saved.append(positions_of(table))
        variants = {f"{b} bps": (saved, hold, b) for b in SWEEP_BPS}
        variants[DELAY] = ([{e: delayed(p) for e, p in s.items()} for s in saved], hold_late, BASE_BPS)
        variants[LONG_SHORT] = ([{e: 2.0 * p - 1.0 for e, p in s.items()} for s in saved], hold, BASE_BPS)
        agents[name] = {}
        for v, (pos, bench, bps) in variants.items():
            seeds = [score([p], bench, market, rf, bps)["alpha_sharpe_daily"] for p in pos]
            agents[name][v] = {**score(pos, bench, market, rf, bps), "seeds_with_positive_alpha": sum(x > 0 for x in seeds),
                               "seeds": len(seeds)}
        on_time, late = (metrics.portfolio_alpha_series(*pooled_sleeves(*variants[v][:2], market, rf, BASE_BPS)[1:], rf)
                         for v in (BASE, DELAY))
        low, high = block_bootstrap_interval(late - on_time)
        delay_effect[name] = {"alpha_annual_display": float((late - on_time).mean() * metrics.TRADING_DAYS),
                              "ci95_low": low, "ci95_high": high}
        for k in ("sharpe_daily", "alpha_sharpe_daily", "alpha_annual_display", "annual_return", "max_drawdown", "annual_costs"):
            if not np.isclose(agents[name][BASE][k], checked[name][k], rtol=0, atol=1e-10):
                raise ValueError(f"{name}: {k} at {BASE} differs from {DSR_JSON.name}")
        # Protocol, Market environment: the long/short alpha is twice the long/flat one, with the same Sharpe ratio
        # (up to buy and hold's single entry cost).
        ls, lf = agents[name][LONG_SHORT], agents[name][BASE]
        if abs(ls["alpha_sharpe_daily"] - lf["alpha_sharpe_daily"]) > 5e-4 or abs(ls["alpha_annual_display"] - 2 * lf["alpha_annual_display"]) > 5e-4:
            raise ValueError(f"{name}: the long/short alpha is not twice the long/flat one")

    def baseline(pos, bps):
        return metrics.summary(metrics.portfolio_returns([sleeve_returns(pos[e], market[e], rf, bps) for e in hr.ETFS]), rf)

    bh = {f"{b} bps": baseline(hold, b) for b in SWEEP_BPS}
    bh[DELAY] = baseline(hold_late, BASE_BPS)
    # Cost at which alpha is zero, by straight line between the sweep points around it.
    break_even = {}
    for name, by_v in agents.items():
        a = [by_v[f"{b} bps"]["alpha_annual_display"] for b in SWEEP_BPS]
        break_even[name] = float(np.interp(0.0, a[::-1], SWEEP_BPS[::-1])) if a[0] > 0 > a[-1] else None
    return {"days": len(days), "agents": agents, "buy_and_hold": bh, "break_even_cost_bps": break_even,
            "delay_effect_on_alpha": delay_effect}


def render(res):
    def pct(x):
        return f"{x:.2%}".replace("-", "−")

    def num(x):
        return f"{x:.4f}".replace("-", "−")

    lines = ["# Honest results: cost sweep, one-day delay and long/short view", "",
             "Generated by `3. Honest Evaluation/run_variant_rescore.py`. The saved positions are scored again with no retraining: "
             "the agents were trained at 2 bps in every row. Evaluation variants fixed in advance: not trials, never used to choose, "
             "and never evidence of an edge. Alpha is over buy and hold under the same cost and delay.", ""]
    for name, by_v in res["agents"].items():
        lines += [f"## {name.split(' ')[0]}", "",
                  "| Variant | Daily Sharpe | Alpha Sharpe (daily) [95% CI] | Alpha per year | Return per year | Costs per year | "
                  "Max drawdown | Seeds with positive alpha |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for v, p in by_v.items():
            label = f"**{v} (main result)**" if v == BASE else v
            lines.append(f"| {label} | {num(p['sharpe_daily'])} | {num(p['alpha_sharpe_daily'])} [{num(p['alpha_sharpe_ci95_low'])}, "
                         f"{num(p['alpha_sharpe_ci95_high'])}] | {pct(p['alpha_annual_display'])} | {pct(p['annual_return'])} | "
                         f"{pct(p['annual_costs'])} | {p['max_drawdown']:.1%} | {p['seeds_with_positive_alpha']} of {p['seeds']} |")
        b = res["break_even_cost_bps"][name]
        lines += ["", f"Alpha is zero at a cost of about {b:.1f} bps per position change." if b is not None
                  else "Alpha does not change sign between 0 and 20 bps.", ""]
        d = res["delay_effect_on_alpha"][name]
        lines += [f"The one-day delay changes alpha by {pct(d['alpha_annual_display'])} a year (95% interval {pct(d['ci95_low'])} to "
                  f"{pct(d['ci95_high'])}, moving-block bootstrap over test days, 21-session blocks, 10,000 draws, seed 0).", ""]
    lines += ["## Buy and hold", "", "| Variant | Daily Sharpe | Return per year | Max drawdown |", "|---|---:|---:|---:|"]
    for v, p in res["buy_and_hold"].items():
        lines.append(f"| {v} | {num(p['sharpe_daily'])} | {pct(p['annual_return'])} | {p['max_drawdown']:.1%} |")
    lines += ["", "Always flat never trades, so it earns the T-bill rate in every variant.", "",
              "Long/short: the alpha is twice the long/flat one and its Sharpe ratio is the same, by construction (protocol, "
              "Market environment), so it is not a separate confirmation."]
    return "\n".join(lines) + "\n"


def main():
    res = evaluate()
    text = render(res)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
