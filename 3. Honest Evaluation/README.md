# 3. Honest Evaluation

Honest evaluation (Step 3). Walk-forward splits with embargo, metrics, baselines and the honest training runs. Owners: Data, Eval.

One notebook per person, named `Firstname.ipynb` (for example `Christina.ipynb`). Code that works and that others rely on moves to `Reference/`.

## Training

Fit a fresh PPO or DQN MLP for each ETF, seed and walk-forward window. Use
seeds 0–9 and one trading environment per fit. The honest split uses 756
training sessions and a 20-session embargo before each six-month test window,
with a 20-return observation lookback and a 2 bps base trading cost.

- Set PPO's `n_steps` to 4,096. This gives the same 4,096 environment
  transitions per rollout as 16 × 256. A rollout can span multiple passes
  through the training window.
- Use the environment's percent log returns and current position directly in
  training and evaluation. Disable `VecNormalize` and any other fitted
  observation transform.
- Multiply the net log-return reward after costs by 100 for both learners.
  Evaluation uses the bare environment, so saved daily returns and costs
  stay in their original log-return units.
- Request 100,000 environment steps per fit, matching the market feasibility
  exercise. PPO completes 25 full rollouts (102,400 steps), and DQN completes
  100,000 steps. The other optimizer settings come from the Acrobot control
  configurations, with PPO's control defaults recorded explicitly.

The [market training configuration](config_market_training.json) records
the selected values. Setting selection used the control and feasibility
results and was completed before evaluating any window from July 2009 onward.
Record any change after the freeze as a new trial.

### Run the honest grid

From the repository root, run the full grid on one cluster node with up to 12
simultaneous fits.

```sh
uv run --locked python "3. Honest Evaluation/run_market_training.py" \
  --owner Francesco --seeds 0 1 2 3 4 5 6 7 8 9 --parallel-fits 12
```

For the laptop fallback, pass only your assigned seeds and use four parallel
fits (the default) or a lower limit if needed.

```sh
uv run --locked python "3. Honest Evaluation/run_market_training.py" \
  --owner Stefan --seeds 2 3 --parallel-fits 4
```

The launcher runs PPO and DQN by default. It appends one run-log row per
algorithm and seed after all four ETFs finish.

If one fit fails, the others keep running and the launcher lists the failed
seeds at the end. If the job stops for any reason, run the same command
again: fits already logged as completed with the same `code_version` are
skipped, so no seed is logged twice. A row marked `buggy` or `crashed` does
not count as done and is run again.

## Week 4 compute check

Run `uv run python "3. Honest Evaluation/time_dev_training.py"` from the
repository root. The timing uses seed 0 and SPY in the last development window
from the baseline configuration. It cuts prices at 1 July 2009 before
computing returns. The development window uses 252 training sessions because
the common four-ETF history cannot supply a 756-session training window and
a six-month evaluation window before the cutoff.

On an Apple M5 CPU with one PyTorch thread, using Stable-Baselines3 2.9.2,
PyTorch 2.15.0 and Gymnasium 1.4.0, the timed fits were:

| Fit | Actual steps | Seconds per fit | Primary serial training hours |
|---|---:|---:|---:|
| PPO | 102,400 | 10.844 | 3.98 |
| DQN | 100,000 | 43.473 | 15.94 |
| Both | | | **19.92** |

The estimate covers model setup and fitting, with 1,320 fits per algorithm
(10 seeds × 4 ETFs × 33 windows). The primary grid has 2,640 fits. Adding
the half-position check gives 5,280 fits and **39.83 serial training hours**
assuming the same time per fit. Allow additional time for evaluation,
scoring, I/O and worker contention when planning the Week 5 schedule.

The half-position check still needs the harness to enable the third action
and carry fractional positions across windows. The scorer also needs to
accept fractional positions before that check can produce protocol scores.
