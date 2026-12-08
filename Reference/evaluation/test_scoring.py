"""Tests for scoring walk-forward histories and logging them. Owner: Eval.

    uv run python -m pytest Reference/evaluation/test_scoring.py

Everything here uses small made-up numbers and a temporary run log, so the
real results/run_log.csv is never touched.
"""

import csv
import json
import math

import numpy as np
import pandas as pd
import pytest

from Reference.data.walk_forward import build_walk_forward_windows
from Reference.evaluation import metrics as m
from Reference.evaluation import scoring as s
from Reference.evaluation.check_run_log import COLUMNS, check_log

DAYS = pd.to_datetime(["2008-03-03", "2008-03-04", "2008-03-05", "2008-03-06"])
RF = pd.Series([0.0001, 0.0001, 0.0002, 0.0002], index=DAYS)


def history(positions, log_returns, costs=None, days=DAYS):
    return pd.DataFrame({
        "date": days,
        "position": positions,
        "return": log_returns,
        "cost": costs if costs is not None else [0.0] * len(days),
    })


def two_etfs():
    return {
        "SPY": history([1, 1, 0, 1], [0.01, -0.02, 0.0, 0.015], [0.0002, 0, 0, 0.0002]),
        "TLT": history([0, 0, 0, 0], [0.0, 0.0, 0.0, 0.0]),
    }


@pytest.fixture
def empty_log(tmp_path):
    path = tmp_path / "run_log.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(COLUMNS)
    return path


# ---------------------------------------------------------------- risk-free rate

def test_risk_free_uses_the_quote_from_before_the_day():
    quotes = pd.Series([5.0, 6.0, 7.0], index=pd.to_datetime(["2008-03-03", "2008-03-04", "2008-03-05"]))
    rf = s.risk_free_for_days(quotes, pd.to_datetime(["2008-03-04", "2008-03-05", "2008-03-06"]))
    # 4 March earns the 3 March quote, never its own close.
    assert rf.tolist() == pytest.approx(list(m.tbill_daily_rate([5.0, 6.0, 7.0])))


def test_risk_free_carries_the_last_quote_over_a_missing_day():
    quotes = pd.Series([5.0, 7.0], index=pd.to_datetime(["2008-03-03", "2008-03-05"]))
    rf = s.risk_free_for_days(quotes, pd.to_datetime(["2008-03-05"]))  # 4 March has no quote
    assert rf.iloc[0] == pytest.approx(m.tbill_daily_rate(5.0))


def test_risk_free_refuses_missing_or_stale_quotes():
    quotes = pd.Series([5.0], index=pd.to_datetime(["2008-03-03"]))
    with pytest.raises(ValueError, match="No T-bill quote"):
        s.risk_free_for_days(quotes, pd.to_datetime(["2008-03-03"]))
    with pytest.raises(ValueError, match="too old"):
        s.risk_free_for_days(quotes, pd.to_datetime(["2008-04-01"]))


# ---------------------------------------------------------------- scoring one run

def test_score_run_matches_metrics_by_hand():
    result, daily = s.score_run(two_etfs(), RF)

    spy = np.expm1([0.01, -0.02, 0.0, 0.015]) + np.array([0, 0, 1, 0]) * RF.to_numpy()
    tlt = RF.to_numpy()  # flat every day: earns the risk-free rate
    port = (spy + tlt) / 2
    assert daily["portfolio_return"].to_numpy() == pytest.approx(port)
    assert daily["SPY_return"].to_numpy() == pytest.approx(spy)
    assert result["sharpe_daily"] == pytest.approx(m.sharpe_ratio(port, RF.to_numpy()))
    assert result["n_days"] == 4
    assert result["exposure"] == pytest.approx((0.75 + 0.0) / 2)
    # SPY changes position 3 times (entry counts), TLT never: mean over sleeves.
    assert result["turnover"] == pytest.approx((3 * 252 / 4 + 0) / 2)
    assert result["annual_costs"] == pytest.approx((0.0004 * 252 / 4 + 0) / 2)


def buy_hold_two_etfs():
    """Buy and hold on the same days: long every day, one entry cost each."""
    return {
        "SPY": history([1, 1, 1, 1], [0.01, -0.02, 0.003, 0.015], [0.0002, 0, 0, 0]),
        "TLT": history([1, 1, 1, 1], [0.004, 0.006, -0.008, 0.001], [0.0002, 0, 0, 0]),
    }


def sleeve(h, rf=RF):
    return m.sleeve_simple_returns(h["return"], h["position"], rf.to_numpy())


def test_score_run_measures_alpha_sleeve_by_sleeve():
    runs, bh = two_etfs(), buy_hold_two_etfs()
    result, _ = s.score_run(runs, RF, buy_hold=bh)
    alpha, beta, series = m.portfolio_alpha(
        [sleeve(runs["SPY"]), sleeve(runs["TLT"])], [sleeve(bh["SPY"]), sleeve(bh["TLT"])], RF.to_numpy())
    assert result["alpha_method"] == "per_sleeve"
    assert (result["alpha_daily"], result["beta"]) == pytest.approx((alpha, beta))
    assert result["alpha_sharpe_daily"] == pytest.approx(m.sharpe_ratio(series))


def test_score_config_compares_every_seed_with_its_own_etf():
    runs = {0: two_etfs(), 1: {"SPY": history([0, 1, 1, 0], [0.0, -0.02, 0.003, 0.0]),
                               "TLT": history([1, 1, 0, 1], [0.004, 0.006, 0.0, 0.001])}}
    bh = buy_hold_two_etfs()
    pooled = s.score_config(runs, RF, buy_hold=bh)
    sleeves = [sleeve(runs[seed][etf]) for seed in (0, 1) for etf in ("SPY", "TLT")]
    benches = [sleeve(bh[etf]) for _ in (0, 1) for etf in ("SPY", "TLT")]
    alpha, beta, series = m.portfolio_alpha(sleeves, benches, RF.to_numpy())
    assert (pooled["alpha_daily"], pooled["beta"]) == pytest.approx((alpha, beta))
    assert pooled["alpha_sharpe_daily"] == pytest.approx(m.sharpe_ratio(series))


def test_buy_and_hold_scored_against_itself_has_no_alpha():
    bh = buy_hold_two_etfs()
    result, _ = s.score_run(bh, RF, buy_hold=bh)
    assert (result["alpha_daily"], result["beta"]) == pytest.approx((0.0, 1.0), abs=1e-12)
    assert math.isnan(result["alpha_sharpe_daily"])


def test_a_portfolio_benchmark_is_refused():
    bench = pd.Series([0.01, -0.01, 0.005, 0.002], index=DAYS)
    with pytest.raises(ValueError, match="sleeve by sleeve"):
        s.score_run(two_etfs(), RF, benchmark=bench)
    with pytest.raises(ValueError, match="sleeve by sleeve"):
        s.score_config({0: two_etfs()}, RF, benchmark=bench)
    with pytest.raises(ValueError, match="sleeve by sleeve"):
        s.log_runs({0: two_etfs()}, RF, algorithm="PPO", owner="Test", config="cfg.json",
                   environment="TradingEnv-v0-dev", run_name="unit", benchmark=bench)


def test_buy_hold_must_cover_every_etf_and_the_same_days():
    bh = buy_hold_two_etfs()
    del bh["TLT"]
    with pytest.raises(ValueError, match="no table for"):
        s.score_run(two_etfs(), RF, buy_hold=bh)
    bh = buy_hold_two_etfs()
    bh["TLT"] = history([1, 1, 1], [0.004, 0.006, -0.008], days=DAYS[:3])
    with pytest.raises(ValueError, match="test days differ"):
        s.score_run(two_etfs(), RF, buy_hold=bh)


def test_score_run_refuses_misaligned_histories():
    bad = two_etfs()
    bad["TLT"] = history([0, 0, 0], [0.0, 0.0, 0.0], days=DAYS[:3])
    with pytest.raises(ValueError, match="test days differ"):
        s.score_run(bad, RF)


def test_score_run_refuses_a_missing_risk_free_day():
    with pytest.raises(ValueError, match="No risk-free rate"):
        s.score_run(two_etfs(), RF.iloc[:3])


# ---------------------------------------------------------------- development slice only

def test_test_period_is_refused_until_the_freeze():
    days = pd.to_datetime(["2009-06-26", "2009-06-29", "2009-06-30", "2009-07-01"])
    h = {"SPY": history([1, 1, 1, 1], [0.01, -0.02, 0.005, 0.01], days=days)}
    rf = pd.Series(0.0, index=days)
    with pytest.raises(ValueError, match="development slice"):
        s.score_run(h, rf)
    result, _ = s.score_run(h, rf, protocol_frozen=True)  # allowed once frozen
    assert result["n_days"] == 4


# ---------------------------------------------------------------- pooling seeds

def test_score_config_pools_every_etf_and_seed():
    runs = {0: two_etfs(), 1: {"SPY": history([0, 0, 0, 0], [0.01, -0.02, 0.0, 0.015]),
                               "TLT": history([1, 1, 1, 1], [0.001, 0.002, -0.001, 0.0])}}
    pooled = s.score_config(runs, RF)

    sleeves = [m.sleeve_simple_returns(h["return"], h["position"], RF.to_numpy())
               for seed in runs for h in runs[seed].values()]
    port = np.mean(sleeves, axis=0)
    assert pooled["sharpe_daily"] == pytest.approx(m.sharpe_ratio(port, RF.to_numpy()))


# ---------------------------------------------------------------- run log

def test_log_runs_writes_one_valid_row_per_seed(empty_log, tmp_path):
    runs = {0: two_etfs(), 1: two_etfs()}
    rows, pooled = s.log_runs(
        runs, RF, algorithm="PPO", owner="Test", config="cfg.json",
        environment="TradingEnv-v0-dev", run_name="unit", notes={"slice": "development"},
        log_path=empty_log, returns_dir=tmp_path / "returns", today="2026-12-07",
    )
    assert len(rows) == 2
    errors, _ = check_log(empty_log)
    assert errors == []

    with open(empty_log, newline="", encoding="utf-8") as f:
        logged = list(csv.DictReader(f))
    assert [r["seed"] for r in logged] == ["0", "1"]
    assert logged[0]["fold"] == "none" and logged[0]["status"] == "completed"
    other = json.loads(logged[0]["other_metrics"])
    assert other["slice"] == "development"
    assert other["etfs"] == ["SPY", "TLT"]
    assert other["first_test_day"] == "2008-03-03"
    assert float(logged[0]["test_sharpe_per_period"]) == pytest.approx(pooled["sharpe_daily"], abs=1e-8)

    saved = pd.read_csv(logged[0]["returns_path"])
    expected, _ = s.score_run(two_etfs(), RF)
    assert len(saved) == 4
    assert m.sharpe_ratio(saved["portfolio_return"], saved["risk_free"]) == pytest.approx(expected["sharpe_daily"])
    assert "config_alpha_sharpe_daily" not in other  # no buy_hold given


def test_log_runs_records_the_pooled_main_claim_measure(empty_log, tmp_path):
    runs = {0: two_etfs(), 1: two_etfs()}
    _, pooled = s.log_runs(
        runs, RF, algorithm="PPO", owner="Test", config="cfg.json",
        environment="TradingEnv-v0-dev", run_name="unit", buy_hold=buy_hold_two_etfs(),
        log_path=empty_log, returns_dir=tmp_path / "returns", today="2026-12-07",
    )
    assert check_log(empty_log)[0] == []
    with open(empty_log, newline="", encoding="utf-8") as f:
        other = json.loads(next(csv.DictReader(f))["other_metrics"])
    assert other["alpha_method"] == "per_sleeve"
    assert other["config_alpha_sharpe_daily"] == pytest.approx(pooled["alpha_sharpe_daily"], abs=1e-6)


def test_log_runs_writes_nothing_when_a_row_is_invalid(empty_log, tmp_path):
    before = empty_log.read_text()
    with pytest.raises(ValueError, match="algorithm"):
        s.log_runs(
            {0: two_etfs()}, RF, algorithm="A2C", owner="Test", config="cfg.json",
            environment="TradingEnv-v0-dev", run_name="unit",
            log_path=empty_log, returns_dir=tmp_path / "returns",
        )
    assert empty_log.read_text() == before
    assert not list((tmp_path / "returns").glob("*.csv"))


def test_append_run_log_refuses_a_repeated_run_id(empty_log, tmp_path):
    rows, _ = s.log_runs(
        {0: two_etfs()}, RF, algorithm="PPO", owner="Test", config="cfg.json",
        environment="TradingEnv-v0-dev", run_name="unit",
        log_path=empty_log, returns_dir=tmp_path / "returns",
    )
    with pytest.raises(ValueError, match="already in the log"):
        s.append_run_log(rows, empty_log)


# ---------------------------------------------------------------- baselines on walk-forward windows

def dev_market(n=700, seed=0):
    """Synthetic returns for two ETFs on business days ending before 1 July 2009."""
    days = pd.bdate_range(end="2009-06-30", periods=n)
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0003, 0.01, (n, 2)), index=days, columns=["SPY", "TLT"])


def dev_windows(returns):
    return build_walk_forward_windows(
        returns.index, first_test_start="2008-01-01", test_end_exclusive="2009-07-01",
        train_sessions=100, gap_sessions=20,
    )


def test_buy_and_hold_pays_its_entry_cost_once_across_windows():
    returns = dev_market()
    windows = dev_windows(returns)
    assert len(windows) == 3
    out = s.baseline_histories("buy_hold", returns, windows, k=20, cost_bps=2)

    spy = out["SPY"]
    n_test = sum(len(w["test_days"]) for w in windows)
    assert len(spy) == n_test
    assert (spy["position"] == 1).all()
    assert spy["cost"].iloc[0] == pytest.approx(0.0002)
    assert (spy["cost"].iloc[1:] == 0).all()  # no new entry at the start of windows 2 and 3
    # Net return is the ETF's own return, less the one entry cost.
    own = returns["SPY"].loc[spy["date"]].to_numpy()
    assert spy["return"].to_numpy() == pytest.approx(own - np.r_[0.0002, np.zeros(n_test - 1)])


def test_always_flat_earns_exactly_the_risk_free_rate():
    returns = dev_market()
    out = s.baseline_histories("flat", returns, dev_windows(returns), k=20, cost_bps=2)
    days = out["SPY"]["date"]
    rf = pd.Series(0.0001, index=days)
    result, daily = s.score_run(out, rf)
    assert daily["portfolio_return"].to_numpy() == pytest.approx(rf.to_numpy())
    assert result["exposure"] == 0 and result["turnover"] == 0
    assert math.isnan(result["sharpe_daily"])  # no excess return at all: undefined


def test_baselines_refuse_a_test_window():
    days = pd.bdate_range("2007-01-01", "2010-06-30")
    returns = pd.DataFrame({"SPY": 0.001}, index=days)
    windows = build_walk_forward_windows(days, first_test_start="2009-07-01",
                                         test_end_exclusive="2010-01-01", train_sessions=100)
    with pytest.raises(ValueError, match="development slice"):
        s.baseline_histories("buy_hold", returns, windows, k=20, cost_bps=2)


def test_baseline_tables_score_like_agent_tables(empty_log, tmp_path):
    """Baselines go through the same logging as an agent and pass the checker."""
    returns = dev_market()
    windows = dev_windows(returns)
    bh = s.baseline_histories("buy_hold", returns, windows, k=20, cost_bps=2)
    rf = pd.Series(0.0001, index=bh["SPY"]["date"])
    s.log_runs({0: bh}, rf, algorithm="buy_hold", owner="Test", config="cfg.json",
               environment="TradingEnv-v0-dev", run_name="unit",
               log_path=empty_log, returns_dir=tmp_path / "returns")
    assert check_log(empty_log)[0] == []


def test_agent_tables_get_alpha_from_buy_and_hold_tables_on_walk_forward_windows():
    returns = dev_market()
    windows = dev_windows(returns)
    bh = s.baseline_histories("buy_hold", returns, windows, k=20, cost_bps=2)
    days = bh["SPY"]["date"]
    rf = pd.Series(0.0001, index=days)
    # a lasting tilt with no timing: always long SPY, always flat TLT
    flat = s.baseline_histories("flat", returns, windows, k=20, cost_bps=2)
    tilt = {"SPY": bh["SPY"], "TLT": flat["TLT"]}
    result, _ = s.score_run(tilt, rf, buy_hold=bh)
    assert result["alpha_daily"] == pytest.approx(0.0, abs=1e-12)
    assert result["beta"] == pytest.approx(0.5)
