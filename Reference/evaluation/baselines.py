"""Baselines: buy and hold, always flat, and the random (time-shifted) trader. Owner: Eval.

Follows the Baselines section of the Reporting Protocol. Every baseline goes
through the same environment as the agent (``run_positions``), so it pays the
same costs under the same timing rule, and is scored with ``metrics``.

- Buy and hold: long on every test day, entered once at the start of the
  continuous record (one entry cost in total).
- Always flat: never invested; earns the risk-free rate, which
  ``metrics.sleeve_simple_returns`` adds on flat days.
- Random trader (secondary): the agent's own positions shifted in time by a
  random number of days, wrapping around. Same time invested, almost the same
  number of trades; only the link between timing and price moves is broken.
  1,000 draws with fixed seeds 0-999.
"""

from __future__ import annotations

import numpy as np

N_RANDOM_DRAWS = 1000


# ---------------------------------------------------------------- positions

def buy_and_hold_positions(n_days):
    """Long every day. Through the environment this pays the entry cost once."""
    return np.ones(int(n_days), dtype=int)


def always_flat_positions(n_days):
    return np.zeros(int(n_days), dtype=int)


def shift_positions(positions, shift):
    """Move a position history ``shift`` days later, wrapping the end to the front."""
    pos = np.asarray(positions)
    if pos.ndim != 1:
        raise ValueError("positions must be one-dimensional")
    return np.roll(pos, int(shift))


def random_shift(positions, rng):
    """One random-trader draw for one sleeve.

    The shift is drawn uniformly from 1 .. n-1, so the draw is never the agent's
    own history (a shift of 0 or n would reproduce it exactly).
    """
    pos = np.asarray(positions)
    n = pos.size
    if n < 2:
        raise ValueError("need at least two days to shift")
    return shift_positions(pos, rng.integers(1, n))


def random_trader_draw(position_sets, seed):
    """One draw: every sleeve (ETF x seed x test window) shifted independently.

    ``position_sets`` is a list of position histories. The draw is fully fixed by
    ``seed``, so draw d always uses ``numpy.random.default_rng(d)``.
    """
    rng = np.random.default_rng(seed)
    return [random_shift(p, rng) for p in position_sets]


def random_trader_draws(position_sets, n_draws=N_RANDOM_DRAWS):
    """Yield (seed, shifted position sets) for seeds 0 .. n_draws-1."""
    for seed in range(n_draws):
        yield seed, random_trader_draw(position_sets, seed)


def random_trader_pvalue(agent_statistic, draw_statistics):
    """p-value of the random-trader test.

    ``draw_statistics`` holds, for each draw, the highest daily excess-return
    Sharpe ratio over every configuration in the search family (so the test is
    corrected for the number of tries). p = (1 + draws at or above the agent) /
    (1 + number of draws). The agent passes if it beats the 95th percentile.
    """
    d = np.asarray(draw_statistics, dtype=float)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("draw_statistics must be a non-empty 1-D series")
    p = (1 + int(np.sum(d >= agent_statistic))) / (1 + d.size)
    passes = bool(agent_statistic > np.percentile(d, 95))
    return p, passes


# ---------------------------------------------------------------- through the environment

def run_positions(log_returns, positions, *, k, cost_bps, days, dates=None):
    """Play a fixed position history through the trading environment.

    ``positions`` has exactly one entry per day in ``days``. Returns the
    environment's per-day records (``position``, ``trade``, ``cost``,
    ``gross_return``, ``net_return``, ``wealth``). For one continuous record,
    pass all test days of all windows together in ``days``: the position then
    carries over between windows and buy and hold pays its entry cost once.
    """
    # imported here so the rest of this module works without gymnasium installed
    from Reference.envs import TradingEnv, run_policy

    env = TradingEnv(log_returns, k=k, cost_bps=cost_bps, days=days, dates=dates)
    return run_policy(env, [int(p) for p in positions])


def history_columns(history):
    """The records as arrays: positions, net log returns, costs."""
    return (
        np.array([row["position"] for row in history], dtype=int),
        np.array([row["net_return"] for row in history], dtype=float),
        np.array([row["cost"] for row in history], dtype=float),
    )


def run_baseline(name, log_returns, *, k, cost_bps, days, dates=None):
    """Run "buy_hold" or "flat" over ``days`` and return the records."""
    from Reference.envs import TradingEnv, run_policy

    makers = {"buy_hold": buy_and_hold_positions, "flat": always_flat_positions}
    if name not in makers:
        raise ValueError(f"unknown baseline {name!r}; use one of {sorted(makers)}")
    env = TradingEnv(log_returns, k=k, cost_bps=cost_bps, days=days, dates=dates)
    n = len(env.unwrapped.days)  # also works for days="all"
    return run_policy(env, [int(p) for p in makers[name](n)])
