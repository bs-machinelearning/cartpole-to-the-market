"""Honest metrics table: pooled results, the spread across seeds and the baselines. Owner: Eval.

From the repo root:

    uv run --locked python "3. Honest Evaluation/run_metrics_table.py"

Reads results/run_log.csv and the saved daily tables in results/returns/ (nothing is
retrained) and writes results/honest_metrics_table.md (the table for the report) and
results/honest_metrics_table.json (every number, seed by seed).

"Pooled" is the protocol's headline series: all ETF x seed sleeves with equal weights. Each
seed is also scored alone, as its own equal-weight ETF portfolio; the table gives the median
and the range over the 10 seeds. The seed spread shows training variability, not sampling
uncertainty (protocol, Metrics).

The script stops if a pooled number differs from results/honest_dsr.json or a seed's number
differs from its run-log row.
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from Reference.evaluation import honest_results as hr  # noqa: E402
from Reference.evaluation import metrics  # noqa: E402

OUT_MD = REPO_ROOT / "results" / "honest_metrics_table.md"
OUT_JSON = REPO_ROOT / "results" / "honest_metrics_table.json"
DSR_JSON = REPO_ROOT / "results" / "honest_dsr.json"
ROWS = [  # (key, label, format)
    ("sharpe_daily", "Sharpe ratio (daily)", "{:.4f}"),
    ("sharpe_annualised_display", "Sharpe ratio (annualised, display only)", "{:.2f}"),
    ("alpha_sharpe_daily", "Alpha Sharpe ratio (daily)", "{:.4f}"),
    ("alpha_annual_display", "Alpha per year", "{:.2%}"),
    ("beta", "Beta", "{:.2f}"),
    ("annual_return", "Return per year", "{:.2%}"),
    ("annual_volatility", "Volatility per year", "{:.2%}"),
    ("max_drawdown", "Maximum drawdown", "{:.1%}"),
    ("exposure", "Exposure", "{:.1%}"),
    ("turnover", "Position changes per year", "{:.1f}"),
    ("annual_costs", "Costs per year", "{:.2%}"),
]
LOGGED = [k for k, _, _ in ROWS if k not in ("sharpe_daily", "alpha_annual_display")]


def score_baseline(row):
    t = hr.read_daily(row["returns_path"])
    returns = metrics.portfolio_returns(list(hr._sleeves(t).values()))
    rf = t["risk_free"].to_numpy(dtype=float)
    positions = [t[f"{e}_position"].to_numpy(dtype=float) for e in hr.ETFS]
    costs = [t[f"{e}_cost"].to_numpy(dtype=float) for e in hr.ETFS]
    if not any(p.any() for p in positions):  # always flat earns exactly cash: no Sharpe ratio
        return {"annual_return": metrics.annual_return(returns), "max_drawdown": metrics.max_drawdown(returns),
                "annual_volatility": metrics.annual_volatility(returns),
                "exposure": 0.0, "turnover": 0.0, "annual_costs": 0.0}
    return metrics.summary(returns, rf, positions=positions, costs=costs)


def check(label, ours, theirs, keys, atol):
    for k in keys:
        if not np.isclose(ours[k], theirs[k], rtol=0, atol=atol):
            raise ValueError(f"{label}: {k} is {ours[k]}, expected {theirs[k]}")


def evaluate():
    rows = hr.read_log()
    pooled_before = json.loads(DSR_JSON.read_text(encoding="utf-8"))["configs"]
    family = hr.search_family(rows)
    names = hr.config_names(list(family))
    agents, baselines = {}, {}
    for key, runs in family.items():
        name, settings = names[key], dict(zip(hr.SETTINGS, key[3:]))
        hashes = {h: settings[h] for h in ("prices_sha256", "risk_free_quotes_sha256")}
        base = {b: hr.baseline_row(rows, b, cost_bps=settings["cost_bps"], hashes=hashes) for b in hr.BASELINES}
        dates = hr.read_daily(base["buy_hold"]["returns_path"]).index
        status, seed_rows, notes = hr.classify(runs, dates)
        if status != "complete":
            raise ValueError(f"{name} is {status}: {notes}")
        keys = [k for k, _, _ in ROWS]
        pooled = hr.pooled(list(seed_rows.values()), base["buy_hold"])[0]
        check(f"{name} pooled", pooled, pooled_before[name], keys, 1e-10)
        seeds = {}
        for seed, row in seed_rows.items():
            s = hr.pooled([row], base["buy_hold"])[0]
            check(f"{name} seed {seed}", s, row["_other"], LOGGED, 1e-6)
            check(f"{name} seed {seed}", s, {"sharpe_daily": float(row["test_sharpe_per_period"])}, ["sharpe_daily"], 1e-7)
            seeds[seed] = {k: float(s[k]) for k in keys}
        spread = {k: {"median": float(np.median([s[k] for s in seeds.values()])),
                      "min": min(s[k] for s in seeds.values()),
                      "max": max(s[k] for s in seeds.values())} for k in keys}
        agents[name] = {"pooled": {k: float(pooled[k]) for k in keys}, "spread": spread, "seeds": seeds}
        scored = {b: score_baseline(base[b]) for b in ("buy_hold", "flat")}
        if baselines and baselines != scored:
            raise ValueError("the configurations use different baselines: one table cannot show both")
        baselines = scored
    return {"agents": agents, "baselines": baselines}


def render(res):
    def fmt(f, x):
        return "n/a" if x is None else f.format(x).replace("-", "−")

    agents, base = res["agents"], res["baselines"]
    short = {n: n.split(" ")[0] for n in agents}
    order = sorted(agents, key=lambda n: short[n], reverse=True)  # PPO, DQN
    lines = ["# Honest results: metrics and spread across seeds", "",
             "Generated by `3. Honest Evaluation/run_metrics_table.py` from the run log and the saved daily tables. "
             "Test period Jul 2009 to Dec 2025, after 2 bps costs. Pooled: all ETF × seed sleeves with equal weights "
             "(the headline series). Seeds: each of the 10 seeds scored alone, median [lowest, highest].", "",
             "| Measure | " + " | ".join(f"{short[n]} pooled | {short[n]} seeds" for n in order)
             + " | Buy and hold | Always flat |",
             "|---|" + "---:|" * (2 * len(order) + 2)]
    for k, label, f in ROWS:
        cells = []
        for n in order:
            s = agents[n]["spread"][k]
            cells += [fmt(f, agents[n]["pooled"][k]), f"{fmt(f, s['median'])} [{fmt(f, s['min'])}, {fmt(f, s['max'])}]"]
        cells += [fmt(f, base[b].get(k)) for b in ("buy_hold", "flat")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    bh = base["buy_hold"]
    lines += ["", "Seeds that beat buy and hold, and seeds with positive alpha:", ""]
    for n in order:
        s = list(agents[n]["seeds"].values())
        lines.append(f"- {short[n]}: {sum(x['sharpe_daily'] > bh['sharpe_daily'] for x in s)} of {len(s)} on the Sharpe ratio, "
                     f"{sum(x['annual_return'] > bh['annual_return'] for x in s)} of {len(s)} on return, "
                     f"{sum(x['alpha_annual_display'] > 0 for x in s)} of {len(s)} with positive alpha.")
    lines += ["", "The seed spread shows training variability, not sampling uncertainty. Averaging the seeds smooths out "
              "part of their individual swings, so the pooled volatility and drawdown can be lower than a typical seed's. "
              "n/a: alpha and beta are measured against buy and hold, and always flat has no Sharpe ratio (it earns exactly cash).", ""]
    return "\n".join(lines)


def main():
    res = evaluate()
    text = render(res)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
