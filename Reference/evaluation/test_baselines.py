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


# A test window is about 126 trading days (six months); positions with some trades.
WINDOW = np.random.default_rng(42).integers(0, 2, 126)


def test_random_shift_keeps_exposure_and_almost_the_trades():
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = b.random_shift(WINDOW, rng)
        assert s.sum() == WINDOW.sum()  # same time invested, exactly
        # wrapping can add or remove a change at the seam and at the start
        assert abs(m.position_changes(s) - m.position_changes(WINDOW)) <= 2


def shift_used(shifted_index, n):
    """Recover the shift from a shifted copy of 0, 1, ..., n-1."""
    return int((n - shifted_index[0]) % n)


def test_no_draw_comes_within_20_days_of_the_agent_either_way():
    # the agent decides from the last 20 returns: a copy moved earlier by 1-20
    # days would peek, one moved later by 1-20 days is a near-copy
    n = 126
    rng = np.random.default_rng(1)
    shifts = {shift_used(b.random_shift(np.arange(n), rng), n) for _ in range(5000)}
    assert min(shifts) == 21 and max(shifts) == n - 21  # both ends are reachable
    for s in shifts:
        assert 21 <= s <= n - 21
        assert min(s, n - s) >= 21  # distance to the agent, measured both ways


def test_smallest_window_that_can_be_shifted():
    rng = np.random.default_rng(2)
    assert shift_used(b.random_shift(np.arange(42), rng), 42) == 21  # only shift possible
    with pytest.raises(ValueError):
        b.random_shift(np.arange(41), rng)


def test_random_shift_never_returns_the_agent_itself():
    rng = np.random.default_rng(3)
    pos = np.zeros(126, dtype=int)
    pos[0] = 1  # every allowed shift moves the single 1
    assert all(not np.array_equal(b.random_shift(pos, rng), pos) for _ in range(100))


# Two test windows of different lengths, each with three sleeves (say ETFs or seeds).
WINDOWS = [
    [WINDOW, WINDOW[::-1].copy(), 1 - WINDOW],
    [np.arange(124) % 2, np.arange(124) // 62, np.ones(124, dtype=int)],
]


def test_draws_are_reproducible_from_their_seed():
    first = dict(b.random_trader_draws(WINDOWS, n_draws=5))
    again = dict(b.random_trader_draws(WINDOWS, n_draws=5))
    assert list(first) == [0, 1, 2, 3, 4]
    for seed in first:
        for wx, wy in zip(first[seed], again[seed]):
            for x, y in zip(wx, wy):
                assert np.array_equal(x, y)
    # and draw 3 is the same whether made alone or in the loop
    for wx, wy in zip(b.random_trader_draw(WINDOWS, 3), first[3]):
        for x, y in zip(wx, wy):
            assert np.array_equal(x, y)


def test_every_sleeve_in_a_window_gets_the_same_shift():
    # label each day by its index, so the shift can be read back from any sleeve
    windows = [[np.arange(126)] * 4, [np.arange(124)] * 4]
    shifts_seen = set()
    for seed in range(50):
        drawn = b.random_trader_draw(windows, seed)
        expected = b.window_shifts([126, 124], seed)
        for w, (n, sleeves) in enumerate(zip([126, 124], drawn)):
            used = {shift_used(p, n) for p in sleeves}
            assert used == {expected[w]}  # one shift for every sleeve in the window
            assert 21 <= expected[w] <= n - 21
        shifts_seen.add(tuple(expected))
    assert len(shifts_seen) > 1  # the shift changes from draw to draw


def test_window_shifts_depend_only_on_the_draw_and_the_lengths():
    assert b.window_shifts([126, 124, 128], 7) == b.window_shifts([126, 124, 128], 7)
    # windows get their own shifts: over many draws the two windows often differ
    differ = sum(a != c for a, c in (b.window_shifts([126, 126], d) for d in range(100)))
    assert differ > 50


def test_shared_shift_keeps_the_sleeves_aligned():
    # two seeds that trade at exactly the same times stay identical after a draw;
    # independent shifts would pull them apart and smooth the null portfolio
    seed_a, seed_b = WINDOW.copy(), WINDOW.copy()
    for d in range(20):
        (a, c), = b.random_trader_draw([[seed_a, seed_b]], d)
        assert np.array_equal(a, c)


def test_a_window_with_sleeves_of_different_lengths_is_refused():
    with pytest.raises(ValueError):
        b.random_trader_draw([[np.zeros(126), np.zeros(125)]], 0)
    with pytest.raises(ValueError):
        b.random_trader_draw([[]], 0)


def test_half_positions_are_shifted_as_they_are():
    pos = np.where(WINDOW == 1, 0.5, 0.0)
    (s,), = b.random_trader_draw([[pos]], 0)
    assert set(np.unique(s)) <= {0.0, 0.5}
    assert s.sum() == pos.sum()


def test_random_trader_pvalue_passes_exactly_at_p_005():
    draws = np.arange(1000) / 1000  # 0.000 .. 0.999
    # 49 draws (0.951 .. 0.999) at or above: p = 50/1001 = 0.04995, passes
    p, passes = b.random_trader_pvalue(0.9505, draws)
    assert p == pytest.approx(50 / 1001) and passes
    # 50 draws (0.950 .. 0.999) at or above: p = 51/1001 = 0.0509, fails
    p, passes = b.random_trader_pvalue(0.9495, draws)
    assert p == pytest.approx(51 / 1001) and not passes
    p, passes = b.random_trader_pvalue(0.5, draws)
    assert p == pytest.approx(501 / 1001) and not passes
    # a tie counts against the family's best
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


def test_half_positions_go_through_the_environment_as_half():
    # 0.5 used to be turned into 0 (flat) by int(); it must hold half the asset
    pos = [0.5, 0.5, 1, 0, 0.5]
    h = b.run_positions(LOG_RETURNS, pos, k=1, cost_bps=10, days=DAYS)
    p, net, cost = b.history_columns(h)
    assert list(p) == pos
    r = LOG_RETURNS[DAYS]
    half = lambda x: math.log1p(0.5 * math.expm1(x))
    # changes: 0 -> 0.5, 0.5 -> 1, 1 -> 0, 0 -> 0.5: sizes 0.5, 0.5, 1, 0.5 at 10 bps
    assert cost == pytest.approx([0.0005, 0, 0.0005, 0.001, 0.0005])
    gross = [half(r[0]), half(r[1]), r[2], 0.0, half(r[4])]
    assert net == pytest.approx(np.array(gross) - cost)
    # and the metrics give a half position half the risk-free rate
    rf = 0.0002
    assert m.sleeve_simple_returns(net, p, rf)[0] == pytest.approx(math.expm1(net[0]) + 0.5 * rf)


def test_whole_positions_are_unchanged_by_the_half_option():
    pos = [1, 0, 1, 0, 1]
    h = b.run_positions(LOG_RETURNS, pos, k=1, cost_bps=10, days=DAYS)
    p, net, _ = b.history_columns(h)
    assert list(p) == pos
    assert net.sum() == pytest.approx(0.08026, abs=1e-5)


def test_positions_other_than_0_half_or_1_are_refused():
    assert b.positions_to_actions([0, 1, 0.5, 1.0]) == ([0, 1, 2, 1], True)
    assert b.positions_to_actions([0, 1]) == ([0, 1], False)
    for bad in ([0.3], [2], [-1], [0.49]):
        with pytest.raises(ValueError):
            b.positions_to_actions(bad)
        with pytest.raises(ValueError):
            b.run_positions(LOG_RETURNS, bad * 5, k=1, cost_bps=0, days=DAYS)


def test_wrong_number_of_positions_is_refused():
    with pytest.raises(ValueError):
        b.run_positions(LOG_RETURNS, [1, 1], k=1, cost_bps=0, days=DAYS)


def test_unknown_baseline_name():
    with pytest.raises(ValueError):
        b.run_baseline("momentum", LOG_RETURNS, k=1, cost_bps=0, days=DAYS)
