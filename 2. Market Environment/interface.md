# Trading environment: interface (v1)

**Owner:** Env (Francesco) · **Status:** v1, describing the code as of 7 Dec 2026. The values the team runs with (window, cost levels, side check) are in the Environment section of the Reporting Protocol, in the team document; [`protocol_proposal.md`](protocol_proposal.md) is the proposal it started from.

`Reference/envs/trading_env.py` is the simulator the agents trade in: one asset, long or flat, one decision per trading day. It follows the Gymnasium template (`reset()`, `step(action)`), so the training code that solves CartPole runs on it unchanged.

## The timing rule

```
day             j-2         j-1          j
close            |           |           |
                             |
the agent sees the returns up to day j-1 and its current position
the agent picks flat or long at this close ...... holds it ...... earns the return of day j
the cost is charged here, only if the position changed
```

`log_returns[j]` is the log return of day j, from the close of day j-1 to the close of day j. The position that earns it is chosen at the close of day j-1 and can depend only on returns up to day j-1.

## What goes in and what comes out

| | |
|---|---|
| Data in | `log_returns`: daily log returns of one asset, in date order |
| Window | `days`: the positions in `log_returns` whose return can be earned (the train or the test window), or `"all"` |
| Observation | the last `k` log returns times `obs_scale` (default 100, so returns are in percent), then the current position (0 or 1). With `peek=True`, one more number: the return about to be earned |
| Action | 0 = flat, 1 = long. It is the position to hold, so repeating it costs nothing |
| Reward | `position × log_returns[j] − (cost_bps / 10 000) × \|position − previous position\|` |
| Wealth | starts at 1; `wealth = exp(sum of the rewards so far)` |
| Episode | starts flat on the first day of `days`, or from the position given to `reset(options={"position": p})`; ends with `truncated=True` after the last one |
| Records | one row per day, in `info` and in `env.history`: `day`, `date` (if `dates` was given), `position`, `trade`, `cost`, `gross_return`, `net_return`, `wealth` |

`k`, `cost_bps` and `days` have no default. A forgotten cost would be the zero-cost shortcut and a forgotten window would mix train and test, so the environment refuses to guess.

`cost_bps` is in basis points: `cost_bps=2` charges 0.0002 of the value traded. Typed as a decimal, `cost_bps=0.0002` would charge almost nothing, so the environment refuses any cost between 0 and 0.01 bps. It cannot catch a percentage (`cost_bps=0.02`), so check all the same that buy and hold's first-day `cost` reads 0.0002.

Rewards are log returns, so adding them up compounds exactly: with a position of 0 or 1, `position × log return` is the change in log wealth.

## Worked example

Prices 100 → 100 → 110 → 121 → 108.9 → 108.9 → 119.79, `k = 1`, cost 10 bps (0.001). The first move is only history. Five days are traded and they return +10%, +10%, −10%, 0 and +10%; in log terms +10% is 0.09531 and −10% is −0.10536.

| Policy | Positions | Total at zero cost | Changes | Total at 10 bps |
|---|---|---|---|---|
| Always flat | 0 0 0 0 0 | 0 | 0 | 0 |
| Always long | 1 1 1 1 1 | 0.18057 | 1 | 0.17957 |
| Switch every day | 1 0 1 0 1 | 0.08526 | 5 | 0.08026 |
| Oracle (long on the up days) | 1 1 0 0 1 | 0.28593 | 3 | 0.28293 |

Three checks you can redo by hand. `exp(0.18057) = 1.1979 = 119.79 / 100`, so always long at zero cost is buy and hold. Each difference between the two totals is `0.001 × changes`. None of the 32 ways of playing the five days beats the oracle.

## Using it

```python
from Reference.envs import TradingEnv, run_policy

env = TradingEnv(log_returns, k=20, cost_bps=2, days=test_days)
policy = lambda obs: model.predict(obs, deterministic=True)[0]   # a trained agent
history = run_policy(env, policy)
daily_net_returns = [row["net_return"] for row in history]

buy_and_hold = run_policy(env, [1] * len(test_days))

# the next test window starts from the position the last one ended with
next_env = TradingEnv(log_returns, k=20, cost_bps=2, days=next_test_days)
next_history = run_policy(next_env, policy, start_position=history[-1]["position"])
```

Two windows chained this way give the same `day`, `position`, `trade`, `cost`, `gross_return` and `net_return` as one long window. The out-of-sample record is therefore continuous: a position held across two windows pays nothing at the boundary, and buy and hold pays its entry cost once. Only `wealth` starts again at 1 in each window; for the whole record take `exp` of the running sum of `net_return`.

The agents are trained on these observations as they are, with no fitted normalisation (Training section of the protocol), so `predict` takes the environment's observation directly.

After `import Reference.envs`, `gym.make("TradingEnv-v0", log_returns=..., k=20, cost_bps=2, days=...)` builds the same environment by name.

## The {0, ½, 1} side check

`TradingEnv(..., half=True)` adds a third action, 2: hold half of wealth in the asset and half in cash. It is off by default, and actions 0 and 1 give the same records, bit for bit, whether it is on or off.

| | |
|---|---|
| Position | 0.5, in the records and in the observation |
| Reward | `log(1 + (exp(log_returns[j]) − 1) / 2) − (cost_bps / 10 000) × \|position − previous position\|`. The first term is the exact log return of the half-and-half holding |
| Cost | a half-step (between 0 and ½, or between ½ and 1) costs half of a full change: 1 bp at 2 bps |
| Start position | `reset(options={"position": 0.5})` is accepted only with `half=True` |

With `half=True` an action is no longer the same number as a position: position 0.5 is action 2. Code that replays saved positions through `run_policy` has to translate them first, with `{0: 0, 1: 1, 0.5: 2}`. `int(0.5)` is 0, so a plain `int()` would turn every half day into a flat day without an error.

## How we know it is right

- `uv run python -m pytest Reference` runs the 84 environment tests, next to Eval's, in a few seconds: the scripted policies above, the timing rule, the cost rule, the peek option, the start position, the half position, and a leakage check (rewriting every return from the day about to be traded onwards leaves the observation unchanged).
- We planted 55 bugs, one at a time, in the version of 16 Nov: reward shifted by a day in either direction, window including the traded day, cost charged on the wrong thing, state surviving a reset, and so on. The tests caught all 55. The code added since then (the start position, the half position and the check on a cost typed as a decimal) got the same treatment on 7 Dec: 17 planted bugs, all caught.
- A second implementation written from the plan, without reading this code, agrees with the environment on 20,150 random cases. A copy of it is in the tests.
- `check_env` from Gymnasium and from Stable-Baselines3 pass with no warnings, with the half position on and off.
- The environment runs about 270,000 steps per second, so it is never the bottleneck.
- On a synthetic market made of random numbers, PPO and DQN find the answer when the peek shows it to them and make nothing on fresh data when it does not. See [`feasibility.py`](feasibility.py) and `results/francesco_feasibility/`.

These are Env's own checks. The outside check is recorded in the Environment section of the protocol (Eval review, 4 Dec): the timing rule was read against the code, and the leakage check was repeated end to end on real SPY prices.

## Assumptions to state in the report

1. **Fill at the close we decide on.** The decision uses the close of day j-1 and the trade is filled at that same price. No return is ever visible at the step that earns it, but a real order has to be sent before the close is known. This is the usual convention for daily data and the one in the plan.
2. **Constant proportional cost.** Every change of position costs the same fraction of the value traded, on every ETF and in every year. No market impact. [`cost_yardstick.py`](cost_yardstick.py) shows what this leaves out: by the yardstick behind the 2 bps, the cost is about 0.4 bps for SPY and 4.5 bps for DBC.
3. **Cash earns nothing inside the environment.** Flat is exactly zero. Interest on cash at the T-bill rate is added afterwards, when Eval scores the returns (`Reference/evaluation/metrics.py`).
4. **No exit cost at the end.** The position held after the last day is not sold, so always long pays the cost once.
5. **Cost in log units.** Wealth is multiplied by `exp(−c)` per change instead of `(1 − c)`. At 2 bps the two differ by 2 parts in 100 million per trade.
6. **Gaps are stepped over.** If `days` is not contiguous, a position held across a gap pays nothing for crossing it and neither earns nor loses the skipped returns.
7. **A half position is kept at exactly half** (side check only). After a day's move the holding is no longer half and half, and bringing it back is not charged. The trade is about a quarter of the day's move: 0.25% of wealth after a 1% day, about 1 bp a year at 2 bps for an agent that is always at half.

## Choices we made, and what we set aside

| Choice | Alternative | Why not |
|---|---|---|
| Log returns inside the environment | Simple returns on a fixed stake | Sums of simple returns do not compound, so "always long equals buy and hold" would hold only roughly. Eval converts to simple returns afterwards, because only those can be averaged across ETFs |
| `days` as a list of positions | A start date and an end date | A range cannot describe the random split of Step 4, where the training days come in separate chunks |
| Reward in natural units | Reward already multiplied by 100 | The reward must match the wealth path. Rescaling for training is one wrapper line on the RL side |
| Fill at the same close | Fill one day later | More conservative, but not the rule in the plan. The protocol covers it without a new option: Eval re-scores the saved positions one day later (the one-day delay check in Metrics) |

## Risks

| Risk | What we do about it |
|---|---|
| Positions in `days` are off by one against the price file, because `np.diff(np.log(prices))` shifts the index by one | `Reference/data/walk_forward.py` builds every window from dated returns and passes `dates`, so each record carries the date of the return it earned |
| A policy is scored from `env.history` after Stable-Baselines3 has reset the environment by itself, which leaves the record empty | Score with `run_policy` on a bare environment, as above |
| The cost is given in decimals or in percent instead of basis points, and almost nothing is charged | The environment refuses a cost between 0 and 0.01 bps, which stops decimals but not percentages. Buy and hold's first-day `cost` must read 0.0002 |
| The peek is switched on by accident | It is off by default, and it changes the size of the observation, so a model trained without it cannot be run with it |

## Questions settled since the first draft

- **Data format.** `Reference/data/walk_forward.py` passes each window as a slice of dated log returns that starts `k` days early, with `days` counted inside that slice.
- **More than one ETF.** Four ETFs (SPY, TLT, GLD, DBC), one environment each. Eval averages the four into one portfolio.
- **Records.** The harness saves `date`, `position`, `return` (the environment's `net_return`, a log return) and `cost`. Eval converts to simple returns and computes the Sharpe ratio on those.
- **Baselines.** Buy and hold and always flat go through `run_policy` (`Reference/evaluation/baselines.py`). The random policy became a copy of the agent's own positions shifted in time.
- **Scaling.** Set in the Training section of the protocol. Observations are used as the environment gives them, returns in percent, with no fitted normalisation. Both agents train on the reward multiplied by 100, through a wrapper in `Reference/data/walk_forward.py`; the environment's own reward and every saved record stay in natural units.
- **Random split.** Set in the Break-it section of the protocol: it changes training only (12 chunks of 63 consecutive sessions) and keeps the usual test days, so a gap can only fall between training chunks, never inside a scored record.
