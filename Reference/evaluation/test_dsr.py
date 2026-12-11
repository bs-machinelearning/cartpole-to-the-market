import math

import numpy as np
import pandas as pd
import pytest

from Reference.evaluation import dsr

# Bailey and Lopez de Prado (2014), numerical example: annualised SR 2.5 over five years of
# daily data (T = 1250), skewness -3, kurtosis 10, annualised V[SR] = 0.5, N = 100 trials.
T = 1250
SR = 2.5 / math.sqrt(250)
V = 0.5 / 250


def test_the_papers_worked_example_gives_about_0_90():
    assert dsr.deflated_sharpe(SR, T, -3, 10, V, 100) == pytest.approx(0.9004, abs=1e-4)
    assert dsr.luck_threshold(V, 100) == pytest.approx(0.1132, abs=1e-4)


def test_the_paper_reaches_0_95_at_46_trials():
    assert dsr.deflated_sharpe(SR, T, -3, 10, V, 46) == pytest.approx(0.9505, abs=1e-4)
    assert dsr.deflated_sharpe(SR, T, -3, 10, V, 47) < 0.95


def test_the_luck_threshold_is_never_below_zero_and_turns_positive_near_1_28():
    assert dsr.luck_threshold(V, 1) == 0.0
    assert dsr.luck_threshold(V, 1.27) == 0.0
    assert dsr.luck_threshold(V, 1.29) > 0.0
    assert dsr.expected_max_sharpe(V, 1.27) < 0  # the raw formula does go negative


def test_with_one_trial_the_dsr_is_the_probabilistic_sharpe_against_zero():
    assert dsr.deflated_sharpe(SR, T, -3, 10, V, 1) == dsr.probabilistic_sharpe(SR, 0.0, T, -3, 10)


def test_effective_trials():
    assert dsr.effective_trials(0.0, 2) == 2
    assert dsr.effective_trials(1.0, 2) == 1
    assert dsr.effective_trials(0.3, 2) == pytest.approx(1.7)
    assert dsr.effective_trials(-0.4, 2) == 2  # a negative rho is set to 0: N-hat never exceeds M
    assert dsr.effective_trials(1 + 1e-12, 2) == 1  # rounding above 1 is clipped


def test_the_spread_has_a_floor():
    assert dsr.variance_with_floor([0.01, 0.0101], 1001) == pytest.approx(1 / 1000)
    assert dsr.variance_with_floor([0.0], 1001) == pytest.approx(1 / 1000)
    assert dsr.variance_with_floor([0.0, 0.2], 1001) == pytest.approx(0.02)


def test_average_correlation_uses_each_pairs_shared_dates_and_skips_series_that_do_not_vary():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=300)
    base = rng.normal(size=300)
    a = pd.Series(base, index=days)
    b = pd.Series(base + rng.normal(size=300), index=days)[50:]  # fewer dates
    flat = pd.Series(np.zeros(300), index=days)
    rho, used = dsr.average_correlation({"a": a, "b": b, "flat": flat})
    assert used == ["a", "b"]
    assert rho == pytest.approx(np.corrcoef(a[50:], b)[0, 1])
    assert dsr.average_correlation({"a": a, "flat": flat}) == (0.0, ["a"])


def test_a_series_that_does_not_vary_gets_sharpe_zero_for_the_spread():
    assert dsr.sharpe_for_spread(np.full(10, 0.001)) == 0.0
    x = np.array([0.01, -0.02, 0.03, 0.0])
    assert dsr.sharpe_for_spread(x) == pytest.approx(x.mean() / x.std(ddof=1))


def test_each_pair_uses_its_own_shared_dates():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2020-01-01", periods=300)
    a = pd.Series(rng.normal(size=300), index=days)
    b = pd.Series(a.to_numpy() + rng.normal(size=300), index=days)
    c = (a * 0.5 + pd.Series(rng.normal(size=300), index=days))[200:]  # only the last 100 days
    rho, _ = dsr.average_correlation({"a": a, "b": b, "c": c})
    expected = np.mean([np.corrcoef(a, b)[0, 1], np.corrcoef(a[200:], c)[0, 1], np.corrcoef(b[200:], c)[0, 1]])
    assert rho == pytest.approx(expected)
