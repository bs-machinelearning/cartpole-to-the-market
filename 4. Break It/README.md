# 4. Break It

Break it on purpose (Step 4). The three shortcuts (random split, zero costs, one-bar peek) as a 2×2×2 factorial, and the decomposition. Owners: Exp, Eval.

One notebook per person, named `Firstname.ipynb` (for example `Christina.ipynb`). Code that works and that others rely on moves to `Reference/`.

## Cell configs

`configs/` holds one config per cell: honest, R, C, P, RC, RP, CP and RCP. Each is the frozen honest config (`3. Honest Evaluation/config_market_training.json`) plus a `break_it` block with the switches; C cells also set `cost_bps` to 0. Nothing else differs, and `Reference/experiments/break_it.py` refuses a file that does. The honest cell reuses the honest runs and is not launched again.

- Load a cell: `load_cell_config("RCP")`; the switches for the harness and launcher: `cell_switches(config)`.
- Regenerate after a change: `uv run python -m Reference.experiments.break_it`.
- Tests: `uv run python -m pytest Reference/experiments`.
