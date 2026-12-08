"""From walk-forward test histories to protocol scores and run-log rows. Owner: Eval.

The walk-forward harness (``Reference.data.walk_forward.run_walk_forward``)
returns, for one ETF and one run, a table with one row per test day:
``date``, ``position`` (0 or 1), ``return`` (the environment's net *log*
return) and ``cost``. This module turns those tables into the protocol's
scores with ``metrics`` and writes them to ``results/run_log.csv``.

    histories   {etf: table}              one run (one seed), every ETF
    runs        {seed: {etf: table}}      one configuration, every seed

Steps, in order:

1. ``risk_free_for_days``: the daily T-bill rate each test day earns when flat.
   The day's return runs from the previous close to this close, so it uses the
   last quote published *before* that day (never a later one).
2. ``score_run``: one sleeve per ETF (simple returns, interest on flat days),
   an equal-weight portfolio of the sleeves, and ``metrics.summary``.
3. ``score_config``: the same, pooling every ETF and every seed into one
   portfolio (the protocol's headline number for a configuration).

Alpha and beta (the main claim) are measured sleeve by sleeve, as the
protocol's Metrics section requires: pass ``buy_hold``, buy and hold's tables
from ``baseline_histories("buy_hold", ...)``, and every sleeve is compared
with buy and hold on its own ETF, over the same test days and with the same
risk-free rate. The sleeves' alpha series are then averaged with equal
weights. A single buy-and-hold portfolio as benchmark is refused: one beta
against it would count a lasting tilt between ETFs as alpha.
4. ``log_runs``: saves each run's daily returns and appends one row per run
   to the run log, checked with ``check_run_log.check_row`` before writing.

``baseline_histories`` produces the same tables for buy and hold and always
flat, playing all test windows as one continuous record, so the baselines go
through exactly the same scoring and logging as the agent.

Development slice: until the protocol is frozen, every function here refuses
dates on or after 1 July 2009, the first day of the held-out test period.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd

from Reference.evaluation import metrics
from Reference.evaluation.check_run_log import COLUMNS, DEFAULT_LOG, REPO_ROOT, check_row

DEVELOPMENT_END = pd.Timestamp("2009-07-01")  # first day of the held-out test period
HISTORY_COLUMNS = ["date", "position", "return", "cost"]
DEFAULT_RETURNS_DIR = REPO_ROOT / "results" / "returns"


# ---------------------------------------------------------------- guard

def check_development_only(dates, *, protocol_frozen=False):
    """Raise if any date is in the held-out test period while the protocol is not frozen."""
    if protocol_frozen:
        return
    dates = pd.DatetimeIndex(dates)
    if len(dates) and dates.max() >= DEVELOPMENT_END:
        raise ValueError(
            f"Found a date on or after {DEVELOPMENT_END.date()} ({dates.max().date()}). "
            "Until the protocol is frozen, only the development slice may be used."
        )


# ---------------------------------------------------------------- risk-free rate

def risk_free_for_days(irx_percent, days, *, max_stale_days=7):
    """Daily simple risk-free rate earned on each of ``days``.

    ``irx_percent`` is a Series of quoted 3-month T-bill yields in percent,
    indexed by quote date. Day d's return runs from the previous close to d's
    close, so d uses the latest quote dated strictly before d. A quote older
    than ``max_stale_days`` calendar days is treated as missing (error), so a
    data gap never passes silently.
    """
    quotes = pd.Series(irx_percent, dtype=float).dropna()
    quotes.index = pd.DatetimeIndex(quotes.index).normalize()
    quotes = quotes.sort_index()
    if quotes.index.has_duplicates:
        raise ValueError("The T-bill quotes contain duplicate dates")

    days = pd.DatetimeIndex(days).normalize()
    where = quotes.index.searchsorted(days, side="left") - 1  # last quote before each day
    if (where < 0).any():
        raise ValueError(f"No T-bill quote before {days[where < 0][0].date()}")
    quote_dates = quotes.index[where]
    stale = (days - quote_dates).days > max_stale_days
    if stale.any():
        raise ValueError(f"The last T-bill quote before {days[stale][0].date()} is too old")
    rates = metrics.tbill_daily_rate(quotes.to_numpy()[where])
    return pd.Series(rates, index=days, name="risk_free")


# ---------------------------------------------------------------- scoring

def _clean_history(history, label):
    missing = [c for c in HISTORY_COLUMNS if c not in history.columns]
    if missing:
        raise ValueError(f"{label}: history is missing columns {missing}")
    h = history.loc[:, HISTORY_COLUMNS].copy()
    h["date"] = pd.to_datetime(h["date"]).dt.normalize()
    if h["date"].duplicated().any() or not h["date"].is_monotonic_increasing:
        raise ValueError(f"{label}: dates must be unique and in order")
    return h.reset_index(drop=True)


def _sleeves(histories, risk_free, *, protocol_frozen):
    """Shared steps: check the tables line up, align rf, build one sleeve per table.

    ``histories`` is {label: table}. Returns (tables, dates, rf, sleeves).
    """
    if not histories:
        raise ValueError("No histories were supplied")
    tables = {label: _clean_history(h, label) for label, h in histories.items()}
    dates = pd.DatetimeIndex(next(iter(tables.values()))["date"])
    for label, h in tables.items():
        if not dates.equals(pd.DatetimeIndex(h["date"])):
            raise ValueError(f"{label}: test days differ from the other histories")
    check_development_only(dates, protocol_frozen=protocol_frozen)

    rf = pd.Series(risk_free, dtype=float)
    rf.index = pd.DatetimeIndex(rf.index).normalize()
    rf = rf.reindex(dates)
    if rf.isna().any():
        raise ValueError(f"No risk-free rate for {rf.index[rf.isna()][0].date()}")
    rf = rf.to_numpy()

    sleeves = {
        label: metrics.sleeve_simple_returns(h["return"], h["position"], rf)
        for label, h in tables.items()
    }
    return tables, dates, rf, sleeves


def _refuse_portfolio_benchmark(benchmark):
    if benchmark is not None:
        raise ValueError(
            "A buy-and-hold portfolio as benchmark is no longer accepted: alpha is measured "
            "sleeve by sleeve (protocol, Metrics). Pass buy_hold={etf: table}, the tables from "
            "baseline_histories('buy_hold', ...)."
        )


def _buy_hold_sleeves(buy_hold, etfs, dates, rf):
    """Buy and hold's simple-return sleeve for each ETF in ``etfs``, on ``dates``.

    Built from buy and hold's own tables with the same rule as every other
    sleeve, so its entry cost and the risk-free rate are treated alike.
    """
    missing = sorted(set(etfs) - set(buy_hold))
    if missing:
        raise ValueError(f"buy_hold has no table for {missing}")
    out = {}
    for etf in sorted(set(etfs)):
        h = _clean_history(buy_hold[etf], f"buy_hold {etf}")
        if not dates.equals(pd.DatetimeIndex(h["date"])):
            raise ValueError(f"buy_hold {etf}: test days differ from the histories being scored")
        out[etf] = metrics.sleeve_simple_returns(h["return"], h["position"], rf)
    return out


def _summary(tables, dates, rf, sleeves, etf_of, buy_hold):
    """Portfolio and summary. ``etf_of`` maps each sleeve label to its ETF."""
    port = metrics.portfolio_returns(list(sleeves.values()))
    alpha_inputs = {}
    if buy_hold is not None:
        bh = _buy_hold_sleeves(buy_hold, [etf_of[label] for label in sleeves], dates, rf)
        alpha_inputs = {
            "sleeves": list(sleeves.values()),
            "sleeve_benchmarks": [bh[etf_of[label]] for label in sleeves],
        }
    result = metrics.summary(
        port,
        rf,
        positions=[h["position"].to_numpy(dtype=float) for h in tables.values()],
        costs=[h["cost"].to_numpy(dtype=float) for h in tables.values()],
        **alpha_inputs,
    )
    return port, result


def score_run(histories, risk_free, *, buy_hold=None, benchmark=None, protocol_frozen=False):
    """Score one run: ``histories`` is {etf: table}, all with the same test days.

    ``risk_free`` is a Series of daily rates indexed by date (see
    ``risk_free_for_days``); ``buy_hold`` optionally buy and hold's tables,
    {etf: table} from ``baseline_histories("buy_hold", ...)`` on the same test
    days, for alpha and beta measured sleeve by sleeve. ``benchmark`` (a
    buy-and-hold portfolio) is refused; see the module notes.

    Returns (summary dict, daily table). The daily table has the portfolio's
    simple return, the risk-free rate and, per ETF, the position, the sleeve's
    simple return and the cost: everything needed to rescore the run later.
    """
    _refuse_portfolio_benchmark(benchmark)
    tables, dates, rf, sleeves = _sleeves(histories, risk_free, protocol_frozen=protocol_frozen)
    port, result = _summary(tables, dates, rf, sleeves, {etf: etf for etf in tables}, buy_hold)

    daily = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "portfolio_return": port, "risk_free": rf})
    for label, h in tables.items():
        daily[f"{label}_position"] = h["position"].to_numpy()
        daily[f"{label}_return"] = sleeves[label]
        daily[f"{label}_cost"] = h["cost"].to_numpy()
    return result, daily


def score_config(runs, risk_free, *, buy_hold=None, benchmark=None, protocol_frozen=False):
    """Score a configuration across seeds: ``runs`` is {seed: {etf: table}}.

    Every ETF x seed table is one sleeve of a single equal-weight portfolio,
    as the protocol asks. With ``buy_hold`` ({etf: table}), each ETF x seed
    sleeve is compared with buy and hold on its own ETF. Returns the summary dict.
    """
    _refuse_portfolio_benchmark(benchmark)
    flat, etf_of = {}, {}
    for seed, histories in runs.items():
        for etf, h in histories.items():
            label = f"{etf}_s{seed}"
            flat[label], etf_of[label] = h, etf
    tables, dates, rf, sleeves = _sleeves(flat, risk_free, protocol_frozen=protocol_frozen)
    _, result = _summary(tables, dates, rf, sleeves, etf_of, buy_hold)
    return result


# ---------------------------------------------------------------- run log

def _json_number(x):
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(x) else round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


def _git_state():
    """(short hash, whether the code has uncommitted changes); ("unknown", None) outside git.

    Changes under results/ are ignored: logging one run must not mark the next as dirty.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"],
            cwd=REPO_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip() != ""
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


def append_run_log(rows, path=DEFAULT_LOG):
    """Append rows to the run log after checking every one; write nothing if any fails."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path} does not have the run-log columns {COLUMNS}")
        used = {row["run_id"] for row in reader}

    problems = []
    for row in rows:
        if list(row) != COLUMNS:
            problems.append(f"{row.get('run_id')}: columns must be exactly {COLUMNS}")
            continue
        errors, _ = check_row(row)
        if row["run_id"] in used:
            errors.append("run_id is already in the log")
        used.add(row["run_id"])
        problems += [f"{row['run_id']}: {e}" for e in errors]
    if problems:
        raise ValueError("Not written to the run log:\n" + "\n".join(problems))

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writerows(rows)


def log_runs(
    runs,
    risk_free,
    *,
    algorithm,
    owner,
    config,
    environment,
    run_name,
    buy_hold=None,
    benchmark=None,
    notes=None,
    log_path=DEFAULT_LOG,
    returns_dir=DEFAULT_RETURNS_DIR,
    protocol_frozen=False,
    today=None,
):
    """Score every run of one configuration and append one row per run.

    ``runs`` is {seed: {etf: table}}. For each seed: ``score_run``, save the
    daily table to ``returns_dir/<run_id>.csv``, build the row. All rows are
    checked first and written together. ``notes`` (a dict) is added to every
    row's other_metrics, e.g. the window settings. The pooled score across
    seeds goes into every row's other_metrics under ``config_sharpe_daily``,
    and, when ``buy_hold`` is given, the pooled main-claim measure under
    ``config_alpha_sharpe_daily``. ``buy_hold`` is buy and hold's tables,
    {etf: table}, as in ``score_run``.

    Returns (rows, pooled summary).
    """
    if not runs:
        raise ValueError("No runs were supplied")
    _refuse_portfolio_benchmark(benchmark)
    pooled = score_config(runs, risk_free, buy_hold=buy_hold, protocol_frozen=protocol_frozen)
    commit, dirty = _git_state()
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ")
    today = today or _date.today().isoformat()
    returns_dir = Path(returns_dir)
    returns_dir.mkdir(parents=True, exist_ok=True)

    rows, files = [], []
    for seed, histories in runs.items():
        result, daily = score_run(histories, risk_free, buy_hold=buy_hold, protocol_frozen=protocol_frozen)
        run_id = f"{stamp}_{run_name}_{algorithm}_s{seed}"
        returns_file = returns_dir / f"{run_id}.csv"
        try:
            returns_path = returns_file.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:  # outside the repo, e.g. in tests
            returns_path = str(returns_file)

        other = {
            **{k: _json_number(v) for k, v in result.items() if k != "sharpe_daily"},
            "etfs": list(histories),
            "first_test_day": daily["date"].iloc[0],
            "last_test_day": daily["date"].iloc[-1],
            "config_seeds": len(runs),
            "config_sharpe_daily": _json_number(pooled["sharpe_daily"]),
            **({"config_alpha_sharpe_daily": _json_number(pooled["alpha_sharpe_daily"])}
               if "alpha_sharpe_daily" in pooled else {}),
            "git_dirty": dirty,
            **(notes or {}),
        }
        sharpe = result["sharpe_daily"]
        rows.append({
            "run_id": run_id,
            "date": today,
            "owner": owner,
            "git_commit": commit,
            "config": str(config),
            "environment": environment,
            "algorithm": algorithm,
            "seed": str(int(seed)),
            "fold": "none",  # one row covers every test window of the run
            "status": "completed",
            "test_sharpe_per_period": "nan" if not math.isfinite(sharpe) else f"{sharpe:.8f}",
            "other_metrics": json.dumps(other, separators=(", ", ": ")),
            "returns_path": returns_path,
        })
        files.append((returns_file, daily))

    # Check the rows before saving anything, so a failure leaves no half-written run.
    for row in rows:
        errors, _ = check_row(row)
        if errors:
            raise ValueError(f"{row['run_id']}: " + "; ".join(errors))
    for returns_file, daily in files:
        daily.to_csv(returns_file, index=False)
    append_run_log(rows, log_path)
    return rows, pooled


# ---------------------------------------------------------------- baselines on the same windows

def baseline_histories(name, log_returns, windows, *, k, cost_bps, protocol_frozen=False):
    """Buy and hold or always flat on the test days of ``windows``, for every ETF.

    ``log_returns`` is a DataFrame of daily log returns, one column per ETF,
    indexed by date. All test days of all windows are played as one episode,
    so the position carries across windows and buy and hold pays its entry
    cost once. Returns {etf: table} in the harness's format.
    """
    from Reference.evaluation.baselines import run_baseline

    test_days = pd.DatetimeIndex([d for w in windows for d in w["test_days"]]).normalize()
    if test_days.empty:
        raise ValueError("The windows have no test days")
    if test_days.has_duplicates or not test_days.is_monotonic_increasing:
        raise ValueError("Test windows must be in order and must not overlap")
    check_development_only(test_days, protocol_frozen=protocol_frozen)

    returns = log_returns.copy()
    returns.index = pd.DatetimeIndex(returns.index).normalize()
    returns = returns.sort_index()
    idx = returns.index.get_indexer(test_days)
    if (idx < 0).any():
        raise ValueError("Every test day needs a return")
    if idx[0] < k:
        raise ValueError("Not enough earlier returns for the observation window")

    out = {}
    for etf in returns.columns:
        records = run_baseline(
            name, returns[etf].to_numpy(), k=k, cost_bps=cost_bps,
            days=idx, dates=returns.index.tolist(),
        )
        out[etf] = pd.DataFrame({
            "date": [r["date"] for r in records],
            "position": [r["position"] for r in records],
            "return": [r["net_return"] for r in records],
            "cost": [r["cost"] for r in records],
        })
    return out
