"""Baselines: buy and hold, always flat, and the random (time-shifted) trader. Owner: Eval.

Follows the Baselines section of the Reporting Protocol. Every baseline goes
through the same environment as the agent (``run_positions``), so it pays the
same costs under the same timing rule, and is scored with ``metrics``.

- Buy and hold: long on every test day, entered once at the start of the
  continuous record (one entry cost in total).
- Always flat: never invested; earns the risk-free rate, which
  ``metrics.sleeve_simple_returns`` adds on flat days.
- Random trader (secondary): the agent's own positions shifted in time by a
  random number of days between 21 and n - 21, wrapping around. Same time
  invested, almost the same number of trades; only the link between timing and
  price moves is broken. 1,000 draws with fixed seeds 0-999.

  One shift is drawn per test window and draw, and every sleeve in that window
  (every ETF, every seed and every configuration in the search family) is
  shifted by it. The seeds see the same data and tend to trade at the same
  times; shifting each sleeve on its own would average that alignment away,
  give a null portfolio that is smoother than the agent's, and make the test
  too easy to pass.

  Why at least 21 days either way: the agent decides at day t's close from the
  last 20 returns. A copy moved earlier by 1-20 days holds positions chosen
  after seeing the returns they earn (a peek), and a copy moved later by 1-20
  days is a near-copy of the agent. Both would score too high and make the bar
  too hard to beat. (Pointed out by Alex, 2 Dec.)
"""

from __future__ import annotations

import numpy as np

N_RANDOM_DRAWS = 1000
OBSERVATION_WINDOW = 20                # k in the protocol
MIN_SHIFT = OBSERVATION_WINDOW + 1     # smallest allowed shift, either way
PASS_P = 0.05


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


def draw_shift(n, rng, min_shift=MIN_SHIFT):
    """One shift for a window of ``n`` days, uniform on ``min_shift`` .. n - ``min_shift``.

    Both ends are included. Because the history wraps around, a shift of s days
    later is the same as n - s days earlier, so every draw stays at least
    ``min_shift`` days away from the agent's own timing in both directions.
    """
    n = int(n)
    if n < 2 * min_shift:
        raise ValueError(f"need at least {2 * min_shift} days to shift by {min_shift} or more each way, got {n}")
    return int(rng.integers(min_shift, n - min_shift + 1))


def random_shift(positions, rng, min_shift=MIN_SHIFT):
    """One sleeve shifted by a fresh random shift (see ``draw_shift``)."""
    pos = np.asarray(positions)
    return shift_positions(pos, draw_shift(pos.size, rng, min_shift))


def window_shifts(window_lengths, seed):
    """The shifts of draw ``seed``: one per test window, in window order.

    Draw d always uses ``numpy.random.default_rng(d)``, so the shifts depend
    only on the draw number and the window lengths.
    """
    rng = np.random.default_rng(seed)
    return [draw_shift(n, rng) for n in window_lengths]


def random_trader_draw(windows, seed):
    """One draw: every sleeve in a test window shifted by that window's shift.

    ``windows`` holds one entry per test window, in date order. Each entry is a
    list (or 2-D array, one row per sleeve) of the position histories of every
    sleeve in that window: every ETF and seed of every configuration that is
    tested together, all of the window's length. One shift is drawn per
    window and applied to all of them, so their alignment is kept. Returns the
    same structure with every history shifted.
    """
    sleeves_by_window = []
    for w, sleeves in enumerate(windows):
        sleeves = [np.asarray(p) for p in sleeves]
        if not sleeves:
            raise ValueError(f"test window {w} has no sleeves")
        n = sleeves[0].size
        if any(p.ndim != 1 or p.size != n for p in sleeves):
            raise ValueError(f"test window {w}: every sleeve must be one-dimensional with the same length")
        sleeves_by_window.append(sleeves)
    shifts = window_shifts([s[0].size for s in sleeves_by_window], seed)
    return [[shift_positions(p, k) for p in sleeves] for sleeves, k in zip(sleeves_by_window, shifts)]


def random_trader_draws(windows, n_draws=N_RANDOM_DRAWS):
    """Yield (seed, shifted windows) for seeds 0 .. n_draws-1."""
    for seed in range(n_draws):
        yield seed, random_trader_draw(windows, seed)


def random_trader_pvalue(family_best, draw_statistics):
    """p-value of the random-trader test, and whether it passes.

    Maximum is compared with maximum. ``family_best`` is the highest daily
    excess-return Sharpe ratio over every configuration in the search family;
    ``draw_statistics`` holds, for each draw, the same maximum after every
    configuration's positions are shifted. p = (1 + draws at or above
    ``family_best``) / (1 + number of draws). The test passes if p <= 0.05.
    """
    d = np.asarray(draw_statistics, dtype=float)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("draw_statistics must be a non-empty 1-D series")
    p = (1 + int(np.sum(d >= family_best))) / (1 + d.size)
    return p, p <= PASS_P


# ---------------------------------------------------------------- through the environment

def positions_to_actions(positions):
    """Environment actions for a position history: 0 -> 0, 1 -> 1, 1/2 -> 2.

    Returns (actions, half), where ``half`` says whether the environment needs
    its third action. Any other position is refused: rounding it, as int()
    would, turns a half position into flat without a word.
    """
    actions, half = [], False
    for p in positions:
        p = float(p)
        if p == 0.0:
            actions.append(0)
        elif p == 1.0:
            actions.append(1)
        elif p == 0.5:
            actions.append(2)
            half = True
        else:
            raise ValueError(f"positions must be 0 (flat), 0.5 (half) or 1 (long), got {p!r}")
    return actions, half


def run_positions(log_returns, positions, *, k, cost_bps, days, dates=None):
    """Play a fixed position history through the trading environment.

    ``positions`` has exactly one entry per day in ``days``, each 0, 0.5 or 1.
    Half positions use the environment's third action (``half=True``), which
    leaves actions 0 and 1 unchanged. Returns the environment's per-day records
    (``position``, ``trade``, ``cost``, ``gross_return``, ``net_return``,
    ``wealth``). For one continuous record, pass all test days of all windows
    together in ``days``: the position then carries over between windows and
    buy and hold pays its entry cost once.
    """
    # imported here so the rest of this module works without gymnasium installed
    from Reference.envs import TradingEnv, run_policy

    actions, half = positions_to_actions(positions)
    env = TradingEnv(log_returns, k=k, cost_bps=cost_bps, days=days, dates=dates, half=half)
    return run_policy(env, actions)


def history_columns(history):
    """The records as arrays: positions (0, 0.5 or 1), net log returns, costs."""
    return (
        np.array([row["position"] for row in history], dtype=float),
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
