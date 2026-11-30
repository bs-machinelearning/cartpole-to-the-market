"""Baseline tests. Owner: Eval.

    uv run python -m pytest Reference/evaluation

The environment tests at the bottom use the toy prices from
``2. Market Environment/interface.md``:
100 -> 100 -> 110 -> 121 -> 108.9 -> 108.9 -> 119.79, k = 1.
Traded days return +10%, +10%, -10%, 0, +10%.
"""

import math

import numpy as np
import pytest

from Reference.evaluation import baselines as b
from Reference.evaluation import metrics as m


# ---------------------------------------------------------------- positions only

def test_buy_and_hold_and_flat_positions():
    assert list(b.buy_and_hold_positions(4)) == [1, 1, 1, 1]
    assert list(b.always_flat_positions(3)) == [0, 0, 0]


def test_shift_wraps_around():
    assert list(b.shift_positions([1, 1, 0, 0, 0], 2)) == [0, 0, 1, 1, 0]
    assert list(b.shift_positions([1, 1, 0, 0, 0], 4)) == [1, 0, 0, 0, 1]


def test_random_shift_keeps_exposure_and_almost_the_trades():
    rng = np.random.default_rng(0)
    pos = np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1])
    for _ in range(200):
        s = b.random_shift(pos, rng)
        assert s.sum() == pos.sum()  # same time invested, exactly
        # wrapping can add or remove a change at the seam and at the start
        assert abs(m.position_changes(s) - m.position_changes(pos)) <= 2


def test_random_shift_never_returns_the_agent_itself():
    pos = np.array([1, 0, 0, 0, 0, 0])  # every non-zero shift moves the single 1
    rng = np.random.default_rng(3)
    assert all(not np.array_equal(b.random_shift(pos, rng), pos) for _ in range(100))


def test_draws_are_reproducible_from_their_seed():
    sets = [np.array([1, 0, 1, 1, 0, 0, 1]), np.array([0, 0, 1, 1, 1, 0, 0])]
    first = dict(b.random_trader_draws(sets, n_draws=5))
    again = dict(b.random_trader_draws(sets, n_draws=5))
    assert list(first) == [0, 1, 2, 3, 4]
    for seed in first:
        for x, y in zip(first[seed], again[seed]):
            assert np.array_equal(x, y)
    # and draw 3 is the same whether made alone or in the loop
    for x, y in zip(b.random_trader_draw(sets, 3), first[3]):
        assert np.array_equal(x, y)


def test_random_trader_pvalue():
    draws = np.arange(1000) / 1000  # 0.000 .. 0.999
    p, passes = b.random_trader_pvalue(0.9905, draws)
    assert p == pytest.approx((1 + 9) / 1001)  # 0.991 .. 0.999 are at or above
    assert passes
    p, passes = b.random_trader_pvalue(0.5, draws)
    assert p == pytest.approx((1 + 500) / 1001)
    assert not passes
    # the agent's own value counts against it when tied
    assert b.random_trader_pvalue(0.999, draws)[0] == pytest.approx(2 / 1001)


# ---------------------------------------------------------------- through the environment

gym = pytest.importorskip("gymnasium")

PRICES = [100, 100, 110, 121, 108.9, 108.9, 119.79]
LOG_RETURNS = np.concatenate([[0.0], np.diff(np.log(PRICES))])
DAYS = [2, 3, 4, 5, 6]  # the five traded days (k = 1, first move is history)


def test_buy_and_hold_at_zero_cost_is_the_asset():
    h = b.run_baseline("buy_hold", LOG_RETURNS, k=1, cost_bps=0, days=DAYS)
    pos, net, cost = b.history_columns(h)
    assert list(pos) == [1] * 5
    assert net.sum() == pytest.approx(0.18057, abs=1e-5)
    assert math.exp(net.sum()) == pytest.approx(119.79 / 100)
    # units check from the protocol: each day's simple return equals the asset's
    assert m.sleeve_simple_returns(net, pos) == pytest.approx([0.1, 0.1, -0.1, 0.0, 0.1])


def test_buy_and_hold_pays_one_entry_cost():
    h = b.run_baseline("buy_hold", LOG_RETURNS, k=1, cost_bps=10, days=DAYS)
    _, net, cost = b.history_columns(h)
    assert cost.sum() == pytest.approx(0.001)
    assert net.sum() == pytest.approx(0.17957, abs=1e-5)


def test_always_flat_earns_exactly_zero_then_rf_in_metrics():
    h = b.run_baseline("flat", LOG_RETURNS, k=1, cost_bps=10, days=DAYS)
    pos, net, cost = b.history_columns(h)
    assert net.sum() == 0.0 and cost.sum() == 0.0
    rf = 0.0002
    assert m.sleeve_simple_returns(net, pos, rf) == pytest.approx([rf] * 5)


def test_switching_policy_matches_the_worked_example():
    h = b.run_positions(LOG_RETURNS, [1, 0, 1, 0, 1], k=1, cost_bps=10, days=DAYS)
    _, net, cost = b.history_columns(h)
    assert cost.sum() == pytest.approx(5 * 0.001)
    assert net.sum() == pytest.approx(0.08026, abs=1e-5)


def test_continuous_record_pays_entry_once_across_windows():
    # two back-to-back "test windows" [2, 3] and [4, 5, 6] run as one record
    h = b.run_baseline("buy_hold", LOG_RETURNS, k=1, cost_bps=10, days=[2, 3] + [4, 5, 6])
    _, _, cost = b.history_columns(h)
    assert cost.sum() == pytest.approx(0.001)


def test_wrong_number_of_positions_is_refused():
    with pytest.raises(ValueError):
        b.run_positions(LOG_RETURNS, [1, 1], k=1, cost_bps=0, days=DAYS)


def test_unknown_baseline_name():
    with pytest.raises(ValueError):
        b.run_baseline("momentum", LOG_RETURNS, k=1, cost_bps=0, days=DAYS)
