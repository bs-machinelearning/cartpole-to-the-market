"""Pooled scores and Deflated Sharpe Ratios of the honest search family, from the saved runs.

Everything is rebuilt from the run log and the daily tables in results/returns/, so nothing
is retrained. Each daily table already holds every sleeve's simple return (cash interest
included), its position and its cost, plus the risk-free rate.

A configuration is one (config file, algorithm, code_version, budget, reward_scale, k) on the
honest environment. Its series pool every ETF x seed sleeve with equal weights (protocol,
Metrics):
  - excess series: the equal-weight portfolio's return minus the risk-free rate;
  - alpha series: each sleeve's excess return minus its own beta x buy and hold's excess
    return on that ETF, averaged across sleeves (the main-claim series).

Limitation: the run log does not record the hyperparameters, so a change to them inside the
same config file without raising code_version cannot be detected here. The rule is to raise
code_version for any change to the config (it defines the trial together with the data).
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from Reference.evaluation import dsr, metrics
from Reference.evaluation.check_run_log import DEFAULT_LOG, REPO_ROOT

HONEST_ENVIRONMENT = "TradingEnv-v0"
BASELINES = {"buy_hold", "flat"}
ETFS = ["SPY", "TLT", "GLD", "DBC"]
PLANNED_SEEDS = tuple(range(10))  # protocol, Training: seeds 0-9
SETTINGS = ("budget", "reward_scale", "k")


def read_log(path=DEFAULT_LOG):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["_other"] = json.loads(r["other_metrics"]) if r["other_metrics"] else {}
    return rows


def _resolve(path, root):
    p = Path(path)
    return p if p.is_absolute() else Path(root) / p


def read_daily(path, root=REPO_ROOT):
    table = pd.read_csv(_resolve(path, root), parse_dates=["date"])
    return table.set_index("date").sort_index()


def _matches(r, cost_bps, hashes):
    """Same cost level and the same data files as the honest protocol."""
    o = r["_other"]
    if o.get("cost_bps") != cost_bps:
        return False
    return all(o.get(k) == v for k, v in (hashes or {}).items())


def search_family(rows, *, cost_bps=2, hashes=None):
    """Group honest agent rows into configurations: {key: [rows]}.

    A row must be on the honest environment, an agent (not a baseline), say "slice": "honest"
    in other_metrics (the market launcher writes it), have the headline cost and, when
    ``hashes`` is given ({"prices_sha256": ..., "risk_free_quotes_sha256": ...}), the frozen
    data. Rows from the break-it experiment, re-scoring variants (cost sweep, one-day delay,
    Stooq, long/short) or the {0, 1/2, 1} side check ("half": true) must use another slice,
    cost or flag, and so stay out.
    """
    family = {}
    for r in rows:
        if r["environment"] != HONEST_ENVIRONMENT or r["algorithm"] in BASELINES:
            continue
        o = r["_other"]
        if o.get("slice") != "honest" or o.get("half") or not _matches(r, cost_bps, hashes):
            continue
        key = (r["config"], r["algorithm"], o.get("code_version"), *(o.get(s) for s in SETTINGS))
        family.setdefault(key, []).append(r)
    return family


def config_names(keys):
    """Readable names; settings are added only where two configurations would share a name."""
    short = {k: f"{k[1]} (code_version {k[2]})" for k in keys}
    out = {}
    for k in keys:
        clash = sum(1 for v in short.values() if v == short[k]) > 1
        out[k] = short[k] + (" [" + ", ".join(f"{s}={v}" for s, v in zip(SETTINGS, k[3:])) + "]" if clash else "")
    return out


def baseline_row(rows, name, *, cost_bps=2, hashes=None):
    """The latest completed honest row of a baseline at the headline cost and on the frozen data."""
    found = [r for r in rows if r["environment"] == HONEST_ENVIRONMENT and r["algorithm"] == name
             and r["status"] == "completed" and r["_other"].get("slice") == "honest"
             and _matches(r, cost_bps, hashes)]
    if not found:
        raise ValueError(f"no completed honest {name} row at {cost_bps} bps on the frozen data")
    return max(found, key=lambda r: r["run_id"])


def _sleeves(table):
    return {etf: table[f"{etf}_return"].to_numpy(dtype=float) for etf in ETFS}


def classify(runs, dates, root=REPO_ROOT, seeds=PLANNED_SEEDS):
    """Decide how one configuration enters the Deflated Sharpe Ratio.

    Returns (status, seed_rows, notes):
      - "buggy": some row is marked buggy. Counts in M, out of V[SR] and rho, never the headline.
      - "partial": some planned seed has no completed row covering every test day. Counts in M,
        out of V[SR] and rho, never the headline.
      - "complete": every planned seed has exactly one completed row covering every test day.
    A crashed or abandoned row for a seed that also has a complete row is a crash re-run with
    the same seed, not a new trial, and is ignored. Two complete rows for one seed is an error.
    """
    notes = []
    if any(r["status"] == "buggy" for r in runs):
        return "buggy", {}, ["has a row marked buggy"]
    full = {}
    for r in runs:
        if r["status"] != "completed":
            continue
        t = read_daily(r["returns_path"], root)
        if not t.index.equals(dates):
            notes.append(f"{r['run_id']}: covers {len(t)} of {len(dates)} test days (partial)")
            continue
        seed = int(r["seed"])
        if seed in full:
            raise ValueError(f"seed {seed} has two complete rows: {full[seed]['run_id']} and {r['run_id']}")
        full[seed] = r
    others = [r for r in runs if r["status"] != "completed"]
    for r in others:
        if int(r["seed"]) in full:
            notes.append(f"{r['run_id']} ({r['status']}): seed re-run and completed, not a new trial")
    missing = [s for s in seeds if s not in full]
    extra = sorted(set(full) - set(seeds))
    if extra:
        notes.append(f"seeds outside the plan ignored: {extra}")
    if missing:
        notes.append(f"no complete row for seeds {missing}")
        return "partial", {s: full[s] for s in seeds if s in full}, notes
    return "complete", {s: full[s] for s in seeds}, notes


def pooled(run_rows, buy_hold_row, root=REPO_ROOT):
    """Pool the given complete runs of one configuration. Returns (summary dict, excess series, alpha series).

    The series are pandas Series indexed by date; every run must cover the same test days as
    buy and hold.
    """
    done = sorted(run_rows, key=lambda r: int(r["seed"]))
    if not done:
        raise ValueError("no runs to pool")
    bh = read_daily(buy_hold_row["returns_path"], root)
    bh_sleeves = _sleeves(bh)

    sleeves, benches, positions, costs = [], [], [], []
    rf = None
    for r in done:
        t = read_daily(r["returns_path"], root)
        if not t.index.equals(bh.index):
            raise ValueError(f"{r['run_id']}: test days differ from buy and hold's")
        if rf is None:
            rf = t["risk_free"].to_numpy(dtype=float)
        elif not np.allclose(t["risk_free"].to_numpy(dtype=float), rf, rtol=0, atol=1e-15):
            raise ValueError(f"{r['run_id']}: risk-free rate differs from the other runs")
        for etf in ETFS:
            sleeves.append(t[f"{etf}_return"].to_numpy(dtype=float))
            benches.append(bh_sleeves[etf])
            positions.append(t[f"{etf}_position"].to_numpy(dtype=float))
            costs.append(t[f"{etf}_cost"].to_numpy(dtype=float))

    port = metrics.portfolio_returns(sleeves)
    result = metrics.summary(port, rf, positions=positions, costs=costs,
                             sleeves=sleeves, sleeve_benchmarks=benches)
    alpha = metrics.portfolio_alpha_series(sleeves, benches, rf)
    lo, hi = metrics.sharpe_interval(alpha)  # rf = 0: the alpha series is already in excess
    result.update({
        "seeds": [int(r["seed"]) for r in done],
        "n_sleeves": len(sleeves),
        "alpha_skewness": metrics.skewness(alpha),
        "alpha_kurtosis": metrics.kurtosis(alpha),
        "alpha_lag1_autocorrelation": metrics.lag1_autocorrelation(alpha),
        "alpha_sharpe_ci95_low": lo,
        "alpha_sharpe_ci95_high": hi,
        "alpha_annual_display": float(alpha.mean() * metrics.TRADING_DAYS),
    })
    return result, pd.Series(port - rf, index=bh.index), pd.Series(alpha, index=bh.index)


def deflate(family_series, headline, n_trials_m, *, series_kind):
    """DSR of ``headline`` against the family. ``family_series`` is {name: Series} of the
    complete configurations, the ones that enter V[SR] and rho.

    V[SR] is the sample variance (ddof = 1) of the configurations' Sharpe ratios, floored at
    1/(T - 1). Returns SR*, T, skewness, kurtosis, rho, N-hat, M, V[SR] (and whether the floor
    was used), SR0 and the DSR at N-hat (decides) and at M (robustness).
    """
    x = family_series[headline].dropna().to_numpy(dtype=float)
    n = x.size
    sr = dsr.sharpe_for_spread(x)
    skew, kurt = metrics.skewness(x), metrics.kurtosis(x)
    sharpes = [dsr.sharpe_for_spread(s.dropna().to_numpy(dtype=float)) for s in family_series.values()]
    raw_var = float(np.var(sharpes, ddof=1)) if len(sharpes) > 1 else float("nan")
    variance = dsr.variance_with_floor(sharpes, n)
    rho, used = dsr.average_correlation(family_series)
    n_hat = dsr.effective_trials(rho, n_trials_m)
    at_n_hat = dsr.deflated_sharpe(sr, n, skew, kurt, variance, n_hat)
    return {
        "series": series_kind,
        "headline": headline,
        "sharpe_daily": sr,
        "n_obs": n,
        "skewness": skew,
        "kurtosis": kurt,
        "M": n_trials_m,
        "rho": rho,
        "rho_configs": used,
        "N_hat": n_hat,
        "variance_across_configs": raw_var,
        "variance_floor": 1.0 / (n - 1),
        "variance_used": variance,
        "floor_used": not (raw_var > 1.0 / (n - 1)),
        "SR0_at_N_hat": dsr.luck_threshold(variance, n_hat),
        "DSR_at_N_hat": at_n_hat,
        "SR0_at_M": dsr.luck_threshold(variance, n_trials_m),
        "DSR_at_M": dsr.deflated_sharpe(sr, n, skew, kurt, variance, n_trials_m),
        "passes": at_n_hat >= 0.95,
    }


def hypothetical(sharpe, n_obs, skew, kurt, trials=(10, 50, 100)):
    """DSR of a series at hypothetical N, with V[SR] at its floor 1/(T - 1) (protocol, Planned configurations)."""
    v = 1.0 / (n_obs - 1)
    return {int(n): {"SR0": dsr.luck_threshold(v, n), "DSR": dsr.deflated_sharpe(sharpe, n_obs, skew, kurt, v, n)}
            for n in trials}


def evaluate(rows, root=REPO_ROOT, *, cost_bps=2, hashes=None, extra_trials=0, seeds=PLANNED_SEEDS):
    """Everything the DSR script reports, as one dict.

    ``extra_trials`` adds post-freeze changes that produced no runs to M (protocol, Changes
    after the freeze): they have no series, so they stay out of V[SR] and rho.
    """
    family = search_family(rows, cost_bps=cost_bps, hashes=hashes)
    if not family:
        raise ValueError("the run log has no honest search-family runs")
    bh_row = baseline_row(rows, "buy_hold", cost_bps=cost_bps, hashes=hashes)
    dates = read_daily(bh_row["returns_path"], root).index
    names = config_names(list(family))
    m = len(family) + int(extra_trials)

    configs, excess, alpha, left_out = {}, {}, {}, {}
    for key in sorted(family, key=lambda k: names[k]):
        name, runs = names[key], family[key]
        status, seed_rows, notes = classify(runs, dates, root, seeds)
        info = {"config": key[0], "algorithm": key[1], "code_version": key[2],
                **dict(zip(SETTINGS, key[3:])), "rows": len(runs), "status": status, "notes": notes}
        if status != "complete":
            left_out[name] = info  # counts in M; out of V[SR] and rho; never the headline
            configs[name] = info
            continue
        summary, ex, al = pooled(list(seed_rows.values()), bh_row, root)
        configs[name] = {**info, **summary}
        excess[name], alpha[name] = ex, al

    if not alpha:
        raise ValueError("no configuration has a complete set of runs")
    # The headline agent is chosen on the alpha series; its excess series is the secondary SR*.
    head = max(alpha, key=lambda k: dsr.sharpe_for_spread(alpha[k].to_numpy()))
    main = deflate(alpha, head, m, series_kind="alpha over buy and hold (main claim)")
    secondary = deflate(excess, head, m, series_kind="excess return over cash (secondary)")
    per_config = {
        name: {"N_hat": deflate(alpha, name, m, series_kind="alpha")["DSR_at_N_hat"],
               "M": deflate(alpha, name, m, series_kind="alpha")["DSR_at_M"]}
        for name in alpha
    }
    return {
        "M": m,
        "extra_trials_without_runs": int(extra_trials),
        "left_out_of_spread_and_rho": left_out,
        "buy_hold_run": bh_row["run_id"],
        "configs": configs,
        "headline": head,
        "main_claim": main,
        "secondary": secondary,
        "dsr_alpha_by_config": per_config,
        "hypothetical_N": hypothetical(main["sharpe_daily"], main["n_obs"], main["skewness"], main["kurtosis"]),
        "conventions": {
            "variance_across_configs": "sample variance (ddof=1), floored at 1/(T-1)",
            "skewness_kurtosis": "scipy bias=False; kurtosis not excess (fisher=False)",
            "correlation": "Pearson, each pair on the dates it shares; negative set to 0",
            "secondary_headline": "the headline agent (chosen on alpha)",
        },
    }


def annualised(x):
    return x * math.sqrt(metrics.TRADING_DAYS)
