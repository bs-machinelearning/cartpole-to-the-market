"""Every metric checked on short series worked out by hand. Owner: Eval.

    uv run python -m pytest Reference/evaluation

The main series used below is five daily simple returns:

    R = +10%, -5%, +2%, 0%, +3%

By hand:
    mean                      = 0.10 / 5 = 0.02
    deviations from the mean  = 0.08, -0.07, 0, -0.02, 0.01
    squared                   = 0.0064, 0.0049, 0, 0.0004, 0.0001  (sum 0.0118)
    sample variance           = 0.0118 / 4 = 0.00295
    daily Sharpe (rf = 0)     = 0.02 / sqrt(0.00295) = 0.36823
    wealth                    = 1.1, 1.045, 1.0659, 1.0659, 1.097877
    max drawdown              = 1 - 1.045 / 1.1 = 0.05
"""

import math

import numpy as np
import pytest

from Reference.evaluation import metrics as m

R = [0.10, -0.05, 0.02, 0.00, 0.03]
SD = math.sqrt(0.00295)


# ---------------------------------------------------------------- conversions

def test_log_to_simple():
    assert m.log_to_simple([math.log(1.1), 0.0, math.log(0.9)]) == pytest.approx([0.1, 0.0, -0.1])


def test_tbill_daily_rate_divides_by_100_and_compounds():
    # ^IRX quotes 5.0 (percent): y = 0.05, daily = 1.05 ** (1/252) - 1
    assert m.tbill_daily_rate(5.0) == pytest.approx(1.05 ** (1 / 252) - 1)
    # 252 daily rates compound back to the yearly yield
    assert (1 + m.tbill_daily_rate(5.0)) ** 252 == pytest.approx(1.05)
    assert m.tbill_daily_rate(0.0) == 0.0


def test_sleeve_adds_interest_only_on_flat_days():
    rf = 0.001
    out = m.sleeve_simple_returns([math.log(1.1), 0.0, math.log(0.95)], [1, 0, 1], rf)
    assert out == pytest.approx([0.10, 0.001, -0.05])


def test_sleeve_with_half_positions_by_hand():
    # r is the environment's net log return, already scaled by the position.
    # day 1: half long, market move +4%      -> 0.04 + 0.5 * 0.001 = 0.0405
    # day 2: half long, move -2%             -> -0.02 + 0.5 * 0.001 = -0.0195
    # day 3: flat                            -> 0 + 1.0 * 0.001 = 0.001
    # day 4: fully long, move +2%            -> 0.02 + 0 * 0.001 = 0.02
    rf = 0.001
    r = [math.log(1.04), math.log(0.98), 0.0, math.log(1.02)]
    out = m.sleeve_simple_returns(r, [0.5, 0.5, 0, 1], rf)
    assert out == pytest.approx([0.0405, -0.0195, 0.001, 0.02])


def test_sleeve_rejects_bad_positions_and_lengths():
    for bad in ([1, 0.3], [1, -1], [1, 2], [0.25, 0]):
        with pytest.raises(ValueError):
            m.sleeve_simple_returns([0.0, 0.0], bad)
    with pytest.raises(ValueError):
        m.sleeve_simple_returns([0.0, 0.0], [1])


def test_portfolio_is_equal_weight_daily():
    # two sleeves: (+10%, 0%) and (0%, -2%) -> (+5%, -1%)
    assert m.portfolio_returns([[0.10, 0.00], [0.00, -0.02]]) == pytest.approx([0.05, -0.01])
    # same thing given as columns of an array
    assert m.portfolio_returns(np.array([[0.10, 0.00], [0.00, -0.02]])) == pytest.approx([0.05, -0.01])


# ---------------------------------------------------------------- Sharpe ratio

def test_sharpe_by_hand():
    assert m.sharpe_ratio(R) == pytest.approx(0.02 / SD)
    assert m.sharpe_ratio(R) == pytest.approx(0.368230, abs=1e-6)


def test_sharpe_subtracts_risk_free():
    # rf = 0.01 every day: excess mean 0.01, same spread
    assert m.sharpe_ratio(R, 0.01) == pytest.approx(0.01 / SD)
    # a series of rf values works too
    assert m.sharpe_ratio(R, [0.01] * 5) == pytest.approx(0.01 / SD)


def test_sharpe_undefined_without_variation():
    # always flat earning exactly rf: excess is zero every day
    assert math.isnan(m.sharpe_ratio([0.001] * 10, 0.001))


def test_annualise_is_display_only_sqrt_252():
    assert m.annualise_sharpe(0.1) == pytest.approx(0.1 * math.sqrt(252))


def test_skew_and_kurtosis_of_symmetric_series():
    x = [-2, -1, 0, 1, 2]
    assert m.skewness(x) == pytest.approx(0.0)
    # kurtosis is NOT excess: a large normal sample gives about 3
    rng = np.random.default_rng(0)
    assert m.kurtosis(rng.standard_normal(200_000)) == pytest.approx(3.0, abs=0.05)


def test_sharpe_standard_error_formula():
    # normal returns: skew 0, kurtosis 3, SR 0.1, n 101
    # sqrt((1 - 0 + (3 - 1)/4 * 0.01) / 100) = sqrt(1.005) / 10
    assert m.sharpe_standard_error(0.1, 101, 0.0, 3.0) == pytest.approx(math.sqrt(1.005) / 10)
    # negative skew with a positive Sharpe makes it wider
    assert m.sharpe_standard_error(0.1, 101, -1.0, 3.0) > m.sharpe_standard_error(0.1, 101, 0.0, 3.0)


def test_sharpe_interval_is_centred_and_95():
    lo, hi = m.sharpe_interval(R)
    sr = m.sharpe_ratio(R)
    assert (lo + hi) / 2 == pytest.approx(sr)
    se = m.sharpe_standard_error(sr, 5, m.skewness(R), m.kurtosis(R))
    assert hi - sr == pytest.approx(1.959964 * se, rel=1e-5)


def test_lag1_autocorrelation():
    assert m.lag1_autocorrelation([1, 2, 3, 4]) == pytest.approx(1.0)
    assert m.lag1_autocorrelation([1, -1, 1, -1, 1]) == pytest.approx(-1.0)


# ---------------------------------------------------------------- other measures

def test_annual_return_is_geometric():
    total = 1.1 * 0.95 * 1.02 * 1.0 * 1.03  # = 1.097877
    assert total == pytest.approx(1.097877)
    assert m.annual_return(R) == pytest.approx(total ** (252 / 5) - 1)
    # 252 days of 0.1% compound, they do not add up
    assert m.annual_return([0.001] * 252) == pytest.approx(1.001**252 - 1)


def test_annual_volatility():
    assert m.annual_volatility(R) == pytest.approx(SD * math.sqrt(252))


def test_wealth_and_max_drawdown_by_hand():
    assert m.wealth_path(R) == pytest.approx([1.1, 1.045, 1.0659, 1.0659, 1.097877])
    assert m.max_drawdown(R) == pytest.approx(0.05)


def test_drawdown_counts_the_start_as_a_peak_and_never_up_is_zero():
    assert m.max_drawdown([-0.10, 0.05]) == pytest.approx(0.10)
    assert m.max_drawdown([0.01, 0.02, 0.0]) == 0.0
    # two dips: the deeper one wins (1.2 -> 0.84 is a 30% fall)
    assert m.max_drawdown([0.2, -0.3, 0.5, -0.1]) == pytest.approx(0.30)


def test_turnover_counts_the_first_entry():
    pos = [1, 1, 0, 0, 1]  # enter, hold, exit, hold, enter: 3 changes
    assert m.position_changes(pos) == 3
    assert m.turnover(pos) == pytest.approx(3 * 252 / 5)
    assert m.turnover([0, 0, 0]) == 0.0
    assert m.position_changes([1] * 10) == 1  # buy and hold pays one entry


def test_turnover_and_exposure_with_half_positions_by_hand():
    # 0 -> 0.5 (half a trade), hold, 0.5 -> 0 (half), 0 -> 1 (one): 2 trades
    pos = [0.5, 0.5, 0, 1]
    assert m.position_changes(pos) == pytest.approx(2.0)
    assert m.turnover(pos) == pytest.approx(2.0 * 252 / 4)
    # (0.5 + 0.5 + 0 + 1) / 4
    assert m.exposure(pos) == pytest.approx(0.5)
    # scaling in and out by halves: 0 -> .5 -> 1 -> .5 -> 0 is four half trades,
    # the same as one full round trip
    assert m.position_changes([0.5, 1, 0.5, 0]) == pytest.approx(2.0)
    assert m.position_changes([1, 0]) == pytest.approx(2.0)
    # a single half entry is half a trade, not truncated to zero
    assert m.position_changes([0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert m.turnover([0.5, 0.5, 0.5]) == pytest.approx(0.5 * 252 / 3)
    # starting from a half position, moving to 1 is half a trade
    assert m.position_changes([1, 1], start_position=0.5) == pytest.approx(0.5)


def test_mean_turnover_averages_sleeves():
    assert m.mean_turnover([[1, 1, 1, 1], [1, 0, 1, 0]]) == pytest.approx((63 + 252) / 2)


def test_exposure():
    assert m.exposure([1, 1, 0, 0, 1]) == pytest.approx(0.6)


def test_annual_costs():
    # 3 trades at 2 bps over 5 days
    costs = [0.0002, 0, 0.0002, 0, 0.0002]
    assert m.annual_costs(costs) == pytest.approx(0.0006 * 252 / 5)


# ---------------------------------------------------------------- versus buy and hold

def test_alpha_beta_recovers_exact_line():
    bench = np.array(R)
    strat = 0.001 + 2.0 * bench  # rf = 0
    alpha, beta = m.alpha_beta(strat, bench)
    assert beta == pytest.approx(2.0)
    assert alpha == pytest.approx(0.001)


def test_alpha_beta_uses_excess_returns():
    bench = np.array(R)
    rf = 0.0005
    strat = rf + 0.001 + 0.5 * (bench - rf)
    alpha, beta = m.alpha_beta(strat, bench, rf)
    assert (alpha, beta) == pytest.approx((0.001, 0.5))


def test_alpha_series_mean_is_alpha_and_buy_and_hold_has_none():
    bench = np.array(R)
    rng = np.random.default_rng(1)
    strat = 0.0002 + 0.7 * bench + 0.001 * rng.standard_normal(5)
    alpha, _ = m.alpha_beta(strat, bench)
    assert m.alpha_series(strat, bench).mean() == pytest.approx(alpha)
    # buy and hold against itself: beta 1, alpha series all zero, Sharpe undefined
    assert m.alpha_beta(bench, bench) == pytest.approx((0.0, 1.0))
    assert math.isnan(m.alpha_sharpe(bench, bench))


# ---------------------------------------------------------------- alpha sleeve by sleeve (main claim)

def test_portfolio_alpha_gives_each_sleeve_its_own_beta():
    rng = np.random.default_rng(7)
    a, b2 = 0.01 * rng.standard_normal(50), 0.01 * rng.standard_normal(50)  # two ETFs' buy and hold
    rf = 0.0001
    noise = 0.001 * rng.standard_normal((2, 50))
    s1 = rf + 0.0003 + 0.8 * (a - rf) + noise[0]   # sleeve on ETF 1
    s2 = rf + 0.0001 + 0.3 * (b2 - rf) + noise[1]  # sleeve on ETF 2
    alpha, beta, series = m.portfolio_alpha([s1, s2], [a, b2], rf)
    (a1, be1), (a2, be2) = m.alpha_beta(s1, a, rf), m.alpha_beta(s2, b2, rf)
    assert beta == pytest.approx((be1 + be2) / 2)
    assert alpha == pytest.approx((a1 + a2) / 2)
    assert series == pytest.approx((m.alpha_series(s1, a, rf) + m.alpha_series(s2, b2, rf)) / 2)
    assert series.mean() == pytest.approx(alpha)
    assert m.portfolio_alpha_sharpe([s1, s2], [a, b2], rf) == pytest.approx(m.sharpe_ratio(series))
    # a 2-D array with one column per sleeve gives the same answer
    assert m.portfolio_alpha_series(np.column_stack([s1, s2]), np.column_stack([a, b2]), rf) == pytest.approx(series)


def test_a_lasting_tilt_between_etfs_is_not_alpha():
    # always long ETF 1 (which did well) and always flat on ETF 2: no timing at all
    rng = np.random.default_rng(8)
    good = 0.002 + 0.01 * rng.standard_normal(250)
    poor = -0.002 + 0.01 * rng.standard_normal(250)
    rf = 0.0
    long_good, flat_poor = good, np.zeros(250)
    alpha, beta, series = m.portfolio_alpha([long_good, flat_poor], [good, poor], rf)
    assert alpha == pytest.approx(0.0, abs=1e-15)
    assert beta == pytest.approx(0.5)
    assert np.allclose(series, 0.0)
    # the old single beta against the equal-weight portfolio calls the tilt alpha
    port = m.portfolio_returns([long_good, flat_poor])
    bh = m.portfolio_returns([good, poor])
    old_alpha, _ = m.alpha_beta(port, bh, rf)
    assert old_alpha > 0.0005


def test_buy_and_hold_has_no_alpha_sleeve_by_sleeve():
    rng = np.random.default_rng(9)
    etfs = [0.01 * rng.standard_normal(30) for _ in range(4)]
    alpha, beta, series = m.portfolio_alpha(etfs, etfs, 0.0001)
    assert (alpha, beta) == pytest.approx((0.0, 1.0), abs=1e-12)
    assert math.isnan(m.sharpe_ratio(series))


def test_portfolio_alpha_checks_its_inputs():
    a = np.array(R)
    with pytest.raises(ValueError):
        m.portfolio_alpha([a, a], [a])            # one benchmark per sleeve
    with pytest.raises(ValueError):
        m.portfolio_alpha([a, a[:4]], [a, a[:4]])  # same length everywhere
    with pytest.raises(ValueError):
        m.portfolio_alpha([], [])


# ---------------------------------------------------------------- summary

S1 = [0.02, -0.01, 0.03, 0.00, 0.01]
S2 = [0.00, -0.03, 0.01, 0.02, 0.03]
B1 = [0.03, -0.02, 0.02, 0.01, 0.00]
B2 = [-0.01, -0.03, 0.02, 0.02, 0.04]


def test_summary_collects_everything():
    port = m.portfolio_returns([S1, S2])
    s = m.summary(port, 0.0, positions=[[1, 1, 0, 0, 1], [0, 1, 1, 1, 1]],
                  costs=[[0.0002, 0, 0.0002, 0, 0.0002], [0, 0.0002, 0, 0, 0]],
                  sleeves=[S1, S2], sleeve_benchmarks=[B1, B2])
    assert s["sharpe_daily"] == pytest.approx(m.sharpe_ratio(port))
    for key in ("sharpe_ci95_low", "alpha_daily", "beta", "alpha_sharpe_daily", "annual_costs", "kurtosis",
                "max_drawdown", "turnover", "exposure"):
        assert key in s
    alpha, beta, series = m.portfolio_alpha([S1, S2], [B1, B2])
    assert (s["alpha_daily"], s["beta"]) == pytest.approx((alpha, beta))
    assert s["alpha_sharpe_daily"] == pytest.approx(m.sharpe_ratio(series))
    assert s["alpha_method"] == "per_sleeve"


def test_summary_by_hand_on_one_series():
    s = m.summary(R, 0.0, positions=[1, 1, 0, 0, 1], costs=[0.0002, 0, 0.0002, 0, 0.0002])
    assert s["sharpe_daily"] == pytest.approx(0.02 / SD)
    assert s["max_drawdown"] == pytest.approx(0.05)
    assert s["turnover"] == pytest.approx(151.2)
    assert s["exposure"] == pytest.approx(0.6)
    assert "alpha_daily" not in s


def test_summary_portfolio_benchmark_still_works_but_warns():
    with pytest.warns(UserWarning, match="not the protocol's main-claim measure"):
        s = m.summary(R, 0.0, benchmark=[0.09, -0.04, 0.03, 0.01, 0.02])
    assert s["alpha_method"] == "portfolio_beta"
    assert (s["alpha_daily"], s["beta"]) == pytest.approx(m.alpha_beta(R, [0.09, -0.04, 0.03, 0.01, 0.02]))


def test_summary_refuses_half_the_sleeve_inputs_or_sleeves_that_do_not_add_up():
    port = m.portfolio_returns([S1, S2])
    with pytest.raises(ValueError):
        m.summary(port, 0.0, sleeves=[S1, S2])
    with pytest.raises(ValueError):
        m.summary(R, 0.0, sleeves=[S1, S2], sleeve_benchmarks=[B1, B2])


def test_inputs_with_nan_are_refused():
    with pytest.raises(ValueError):
        m.sharpe_ratio([0.01, float("nan"), 0.02])
