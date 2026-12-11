"""Pooled scores and Deflated Sharpe Ratios of the honest search family, from the saved runs.

Everything is rebuilt from the run log and the daily tables in results/returns/, so nothing
is retrained. Each daily table already holds every sleeve's simple return (cash interest
included), its position and its cost, plus the risk-free rate.

A configuration is one (config file, algorithm, code_version) on the honest environment.
Its series pool every ETF x seed sleeve with equal weights (protocol, Metrics):
  - excess series: the equal-weight portfolio's return minus the risk-free rate;
  - alpha series: each sleeve's excess return minus its own beta x buy and hold's excess
    return on that ETF, averaged across sleeves (the main-claim series).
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


def search_family(rows):
    """Group honest agent rows into configurations: {key: [rows]}.

    Honest environment only, baselines and development rows excluded. A row must say
    "slice": "honest" in other_metrics (the market launcher writes it), so rows logged later
    by the break-it experiment or by re-scoring variants (cost sweep, one-day delay, Stooq)
    stay out unless they claim to be honest runs: give those a different slice. The
    {0, 1/2, 1} side check (other_metrics "half": true) is not in the search family either.
    """
    family = {}
    for r in rows:
        if r["environment"] != HONEST_ENVIRONMENT or r["algorithm"] in BASELINES:
            continue
        if r["_other"].get("slice") != "honest" or r["_other"].get("half"):
            continue
        key = (r["config"], r["algorithm"], r["_other"].get("code_version"))
        family.setdefault(key, []).append(r)
    return family


def config_name(key):
    _, algorithm, code_version = key
    return f"{algorithm} (code_version {code_version})"


def baseline_row(rows, name):
    """The latest completed honest row of a baseline ("buy_hold" or "flat")."""
    found = [r for r in rows if r["environment"] == HONEST_ENVIRONMENT
             and r["algorithm"] == name and r["status"] == "completed"]
    if not found:
        raise ValueError(f"no completed honest {name} row in the run log")
    return max(found, key=lambda r: r["run_id"])


def _sleeves(table):
    return {etf: table[f"{etf}_return"].to_numpy(dtype=float) for etf in ETFS}


def pooled(run_rows, buy_hold_row, root=REPO_ROOT):
    """Pool completed runs of one configuration. Returns (summary dict, excess series, alpha series).

    The series are pandas Series indexed by date. Only completed rows are pooled; every run
    must cover the same test days.
    """
    done = sorted((r for r in run_rows if r["status"] == "completed"), key=lambda r: int(r["seed"]))
    if not done:
        raise ValueError("no completed runs to pool")
    bh = read_daily(buy_hold_row["returns_path"], root)
    bh_sleeves = _sleeves(bh)

    sleeves, benches, positions, costs = [], [], [], []
    dates, rf = None, None
    for r in done:
        t = read_daily(r["returns_path"], root)
        if dates is None:
            dates, rf = t.index, t["risk_free"].to_numpy(dtype=float)
            if not dates.equals(bh.index):
                raise ValueError("buy and hold's test days differ from the runs'")
        elif not t.index.equals(dates):
            raise ValueError(f"{r['run_id']}: test days differ from the other runs")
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
    alpha_ex = pd.Series(alpha, index=dates)
    lo, hi = metrics.sharpe_interval(alpha)  # rf = 0: the alpha series is already in excess
    result.update({
        "seeds": [int(r["seed"]) for r in done],
        "n_sleeves": len(sleeves),
        "alpha_skewness": metrics.skewness(alpha),
        "alpha_kurtosis": metrics.kurtosis(alpha),
        "alpha_sharpe_ci95_low": lo,
        "alpha_sharpe_ci95_high": hi,
        "alpha_annual_display": float(alpha.mean() * metrics.TRADING_DAYS),
    })
    return result, pd.Series(port - rf, index=dates), alpha_ex


def deflate(family_series, headline, n_trials_m, *, series_kind):
    """DSR of ``headline`` against the family. ``family_series`` is {name: Series} of the
    configurations that enter V[SR] and rho (full, non-buggy runs).

    Returns a dict with SR*, T, skewness, kurtosis, rho, N-hat, M, V[SR] (and whether the floor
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
        "DSR_at_N_hat": dsr.deflated_sharpe(sr, n, skew, kurt, variance, n_hat),
        "SR0_at_M": dsr.luck_threshold(variance, n_trials_m),
        "DSR_at_M": dsr.deflated_sharpe(sr, n, skew, kurt, variance, n_trials_m),
        "passes": dsr.deflated_sharpe(sr, n, skew, kurt, variance, n_hat) >= 0.95,
    }


def hypothetical(sharpe, n_obs, skew, kurt, trials=(10, 50, 100)):
    """DSR of a series at hypothetical N, with V[SR] at its floor 1/(T - 1) (protocol, Planned configurations)."""
    v = 1.0 / (n_obs - 1)
    return {int(n): {"SR0": dsr.luck_threshold(v, n), "DSR": dsr.deflated_sharpe(sharpe, n_obs, skew, kurt, v, n)}
            for n in trials}


def evaluate(rows, root=REPO_ROOT):
    """Everything the DSR script reports, as one dict."""
    family = search_family(rows)
    if not family:
        raise ValueError("the run log has no honest search-family runs")
    bh_row = baseline_row(rows, "buy_hold")
    m = len(family)

    configs, excess, alpha, excluded = {}, {}, {}, {}
    for key, runs in sorted(family.items(), key=lambda kv: config_name(kv[0])):
        name = config_name(key)
        statuses = sorted({r["status"] for r in runs})
        info = {"config": key[0], "algorithm": key[1], "code_version": key[2],
                "rows": len(runs), "statuses": statuses}
        if "buggy" in statuses or "completed" not in statuses or statuses != ["completed"]:
            # Counts in M; left out of V[SR] and rho (buggy, abandoned or partial).
            excluded[name] = info
            configs[name] = info
            continue
        summary, ex, al = pooled(runs, bh_row, root)
        configs[name] = {**info, **summary}
        excess[name], alpha[name] = ex, al

    if not alpha:
        raise ValueError("no configuration has complete runs to score")
    head_alpha = max(alpha, key=lambda k: dsr.sharpe_for_spread(alpha[k].to_numpy()))
    head_excess = max(excess, key=lambda k: dsr.sharpe_for_spread(excess[k].to_numpy()))
    main = deflate(alpha, head_alpha, m, series_kind="alpha over buy and hold (main claim)")
    secondary = deflate(excess, head_excess, m, series_kind="excess return over cash (secondary)")
    per_algorithm = {
        name: deflate(alpha, name, m, series_kind="alpha over buy and hold")["DSR_at_N_hat"]
        for name in alpha
    }
    return {
        "M": m,
        "left_out_of_spread_and_rho": excluded,
        "buy_hold_run": bh_row["run_id"],
        "configs": configs,
        "headline": head_alpha,
        "main_claim": main,
        "secondary": secondary,
        "dsr_alpha_by_config": per_algorithm,
        "hypothetical_N": hypothetical(main["sharpe_daily"], main["n_obs"], main["skewness"], main["kurtosis"]),
    }


def annualised(x):
    return x * math.sqrt(metrics.TRADING_DAYS)
