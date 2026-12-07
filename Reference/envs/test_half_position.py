"""Tests for the {0, 1/2, 1} side check (``half=True``). Run with: uv run python -m pytest Reference

Every expected number on the toy series can be redone by hand: a half position
moves by half the asset's simple return, so +10% becomes +5% and -10% becomes -5%.
"""

import itertools
import math
import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from Reference.envs import ENV_ID, FLAT, HALF, LONG, TradingEnv, run_policy

PRICES = [100.0, 100.0, 110.0, 121.0, 108.9, 108.9, 119.79]  # same toy series as test_trading_env.py
RETURNS = np.diff(np.log(PRICES))  # [0, UP, UP, DOWN, 0, UP]; with k = 1 five days are traded
UP, DOWN = math.log(1.1), math.log(0.9)
COST_BPS, COST = 10.0, 0.001


def make(cost_bps=0.0, returns=RETURNS, k=1, days="all", **kwargs):
    return TradingEnv(returns, k=k, cost_bps=cost_bps, days=days, **kwargs)


def total(history):
    return sum(row["net_return"] for row in history)


def test_half_is_off_by_default():
    assert make().action_space.n == 2
    assert make(half=True).action_space.n == 3
    env = make()
    env.reset()
    with pytest.raises(ValueError):
        env.step(HALF)


def test_actions_0_and_1_give_identical_records_with_half_on():
    rng = np.random.default_rng(11)
    for _ in range(200):
        n, k = int(rng.integers(3, 40)), int(rng.integers(1, 3))
        returns, cost_bps, peek = rng.normal(0, 0.01, n), float(rng.choice([0.0, 2.0, 10.0])), bool(rng.integers(2))
        actions = rng.integers(2, size=n - k).tolist()
        plain = make(cost_bps, returns, k=k, peek=peek)
        wide = make(cost_bps, returns, k=k, peek=peek, half=True)
        obs_a, _ = plain.reset()
        obs_b, _ = wide.reset()
        for action in actions:
            assert np.array_equal(obs_a, obs_b)
            obs_a, reward_a, *_ = plain.step(action)
            obs_b, reward_b, *_ = wide.step(action)
            assert reward_a == reward_b  # bit for bit, not approximately
        assert plain.history == wide.history


def test_always_half_at_zero_cost_moves_by_half_the_simple_return():
    history = run_policy(make(0.0, half=True), [HALF] * 5)
    # The asset moves +10%, +10%, -10%, 0, +10%; half of wealth moves +5%, +5%, -5%, 0, +5%.
    assert [row["gross_return"] for row in history] == pytest.approx(
        [math.log(1.05), math.log(1.05), math.log(0.95), 0.0, math.log(1.05)], abs=1e-15)
    assert history[-1]["wealth"] == pytest.approx(1.05 * 1.05 * 0.95 * 1.0 * 1.05, abs=1e-12)  # 1.09974375


def test_a_half_step_pays_half_the_cost():
    history = run_policy(make(COST_BPS, half=True), [HALF, LONG, HALF, FLAT, LONG])
    assert [row["position"] for row in history] == [0.5, 1, 0.5, 0, 1]
    assert [row["trade"] for row in history] == [0.5, 0.5, 0.5, 0.5, 1]
    assert [row["cost"] for row in history] == pytest.approx([COST / 2] * 4 + [COST], abs=1e-15)
    assert sum(row["trade"] for row in history) == 3  # turnover is the sum of |change of position|


def test_holding_half_is_free():
    history = run_policy(make(COST_BPS, half=True), [HALF] * 5)
    assert [row["cost"] for row in history] == pytest.approx([COST / 2, 0, 0, 0, 0], abs=1e-15)


def test_observation_shows_the_half_position():
    env = make(0.0, half=True)
    obs, _ = env.reset()
    seen = [obs[1]]
    for action in [HALF, HALF, LONG, FLAT, HALF]:
        obs, *_ = env.step(action)
        seen.append(obs[1])
    assert seen == [0, 0.5, 0.5, 1, 0, 0.5]


def test_matches_a_cash_and_asset_mix_on_random_cases():
    # Second statement of the rule: each day wealth is multiplied by (1 + p (exp(r) - 1)) for the
    # move, then by exp(-cost |p - previous p|) for the trade, with p in {0, 1/2, 1}.
    rng = np.random.default_rng(2027)
    share = {FLAT: 0.0, LONG: 1.0, HALF: 0.5}
    for _ in range(300):
        n, k = int(rng.integers(3, 40)), int(rng.integers(1, 6))
        if n <= k:
            continue
        returns, cost_bps = rng.normal(0, 0.02, n), float(rng.choice([0.0, 2.0, 10.0]))
        actions = rng.integers(3, size=n - k).tolist()
        history = run_policy(make(cost_bps, returns, k=k, half=True), actions)
        p_before, wealth = 0.0, 1.0
        for row, action, r in zip(history, actions, returns[k:]):
            p = share[action]
            wealth *= (1 + p * math.expm1(r)) * math.exp(-cost_bps * 1e-4 * abs(p - p_before))
            assert row["wealth"] == pytest.approx(wealth, rel=1e-12)
            p_before = p


def test_half_never_beats_knowing_tomorrow():
    for cost_bps in (0.0, COST_BPS):
        best = max(total(run_policy(make(cost_bps, half=True), list(a)))
                   for a in itertools.product((FLAT, LONG, HALF), repeat=5))
        oracle = total(run_policy(make(cost_bps, half=True), [LONG, LONG, FLAT, FLAT, LONG]))
        assert oracle == pytest.approx(best, abs=1e-12)


def test_observation_never_contains_the_future_with_half_on():
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.01, 40)
    actions = rng.integers(3, size=35).tolist()
    for s in range(35):
        tampered = returns.copy()
        tampered[5 + s:] = rng.normal(0, 0.05, 35 - s)
        seen = []
        for series in (returns, tampered):
            env = make(COST_BPS, series, k=5, half=True)
            obs, _ = env.reset()
            for action in actions[:s]:
                obs, *_ = env.step(action)
            seen.append(obs)
        assert np.array_equal(seen[0], seen[1])


def test_bad_actions_are_rejected_with_half_on():
    env = make(0.0, half=True)
    env.reset()
    for action in (3, -1, 0.5, None):
        with pytest.raises(ValueError):
            env.step(action)


def test_gymnasium_check_env_passes_with_half_on():
    for peek in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            env = make(COST_BPS, np.random.default_rng(6).normal(0, 0.01, 50), k=5, peek=peek, half=True)
            check_env(env, skip_render_check=True)


def test_stable_baselines3_check_env_passes_with_half_on():
    sb3_checker = pytest.importorskip("stable_baselines3.common.env_checker")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sb3_checker.check_env(make(COST_BPS, np.random.default_rng(7).normal(0, 0.01, 50), k=5, half=True), warn=True)


def test_half_can_be_switched_on_by_name():
    env = gym.make(ENV_ID, log_returns=RETURNS, k=1, cost_bps=0.0, days="all", half=True)
    assert env.action_space.n == 3
    assert run_policy(env, [HALF] * 5)[-1]["wealth"] == pytest.approx(1.09974375, abs=1e-12)


def test_two_windows_carrying_a_half_position_equal_one_window():
    actions = [HALF, HALF, LONG, HALF, FLAT]
    whole = run_policy(make(COST_BPS, half=True), actions)
    first = run_policy(make(COST_BPS, days=[1, 2], half=True), actions[:2])
    assert first[-1]["position"] == 0.5
    second = run_policy(make(COST_BPS, days=[3, 4, 5], half=True), actions[2:],
                        start_position=first[-1]["position"])
    assert [r["net_return"] for r in first + second] == [r["net_return"] for r in whole]


def test_a_half_start_position_needs_half_on():
    with pytest.raises(ValueError):
        make(COST_BPS).reset(options={"position": 0.5})
    obs, _ = make(COST_BPS, half=True).reset(options={"position": 0.5})
    assert obs[1] == 0.5
