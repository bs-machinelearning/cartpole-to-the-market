# Honest Market Grid Report (10 Seeds, Cluster Run)

Owner: Env (cluster execution and run-log submission)

Status: full 10-seed honest market grid completed, verified and logged on `main` (`aec7eef`) alongside Eval's honest `buy_hold` and `flat` baselines (`63333e6`). This document summarises the logged numbers and diagnostic breakdowns for the team; final evaluation tables, random-matched-turnover p-values, Deflated Sharpe Ratios and `Report.typ` sections remain with Eval.

## 1. Provenance and Execution Summary

- **Protocol & config**: `3. Honest Evaluation/config_market_training.json` (`code_version: 1`, `budget: 100000`, `reward_scale: 100`, `k: 20`, `cost_bps: 2`, `device: cpu`, `torch_threads: 1`).
- **Data hashes (SHA-256)**:
  - Prices (`proposed_primary_adjusted_closes.csv`): `0549ef9b35961437376080e4b3c050c6f46f239d1472ed77321377376292c58e`
  - Risk-free (`risk_free_quotes.csv`): `e00fb130d92d2875edae1a47f452525eed9b770fde2a841b7f1464d65a7bd4fd`
- **Evaluation window**: 2009-07-01 to 2025-12-31 (`4,152` trading sessions, 33 semi-annual walk-forward test windows, 756-session train window + 21-session embargo gap, 4 equal-weight ETF sleeves: `SPY`, `TLT`, `GLD`, `DBC`).
- **Cluster execution**: Bocconi HPC (`stud` partition, `gnode03`, 12 CPUs, Intel Xeon Gold 6326 @ 2.90 GHz, Python 3.12.13, `torch 2.15.0`, `stable-baselines3 2.9.2`, `gymnasium 1.4.0`).
- **Training commit**: `9ac1b9a` (`git_dirty: false`).
- **Logged commits on `main`**:
  - `63333e6` — Honest `buy_hold` and `flat` baselines (Eval).
  - `aec7eef` — 2 cluster dev pilot runs (`s0` PPO & DQN) + 20 honest market runs (`s0`–`s9` PPO & DQN; 2,640 fits total in `10h 22m 06s`, exit code `0`).
- **Checks passed on `main`**: `uv run python -m Reference.evaluation.check_run_log` (`0 error(s)`) and `uv run python -m pytest Reference -q` (`194 passed`). Every honest return CSV in `results/returns/` has 4,152 rows, zero NaNs, and positions strictly in `{0, 1}`.

## 2. Headline Results (Pooled 10-Seed Series vs Honest Baselines)

All figures below are **net of 2 bps per trade**. Daily Sharpe is the protocol's primary unit; annualised Sharpe (`× √252`), 95% confidence intervals (Lo/Mertens standard error), and per-sleeve alpha vs each ETF's Buy & Hold follow `Reference/evaluation/metrics.py`.

| Strategy | Daily Sharpe | Ann. Sharpe [95% CI] | Ann. Return | Ann. Vol | Max DD | Beta | Alpha (ann.) | Alpha Sharpe | Exposure | Turnover/yr | Ann. Costs | Final Wealth (100→) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Buy & Hold** | `+0.04512` | **`+0.716`** `[+0.229, +1.203]` | `+7.77%` | `9.23%` | `19.43%` | `1.000` | — | — | `100.0%` | `0.1×` | `0.00%` | `343.3` |
| **Always Flat (T-bill)** | — | — | `+1.31%` | `0.11%` | `0.00%` | `0.000` | — | — | `0.0%` | `0.0×` | `0.00%` | `124.0` |
| **PPO (pooled 10 seeds)** | `+0.02634` | **`+0.418`** `[-0.066, +0.902]` | `+3.72%` | `6.05%` | `18.29%` | `0.562` | **`-1.39%`** | **`-0.439`** | `56.4%` | `108.1×` | `2.16%` | `182.5` |
| **DQN (pooled 10 seeds)** | `+0.01337` | **`+0.212`** `[-0.272, +0.696]` | `+2.36%` | `5.54%` | `15.61%` | `0.520` | **`-2.33%`** | **`-0.898`** | `53.2%` | `120.1×` | `2.40%` | `146.8` |

### Key Takeaways

1. **Zero positive alpha across all 20 runs.** Every single PPO seed (`0/10`) and every single DQN seed (`0/10`) produces negative per-sleeve alpha and negative alpha Sharpe against Buy & Hold.
2. **Total return is market beta minus churn.** Both agents stay invested slightly over half the time (exposure `56.4%` PPO, `53.2%` DQN; beta `0.562` and `0.520`), capturing roughly half of the 2009–2025 market drift while turning over the portfolio `108.1×/yr` (PPO) and `120.1×/yr` (DQN). At 2 bps per trade, transaction costs alone drain `2.16%/yr` (PPO) and `2.40%/yr` (DQN).
3. **DQN barely clears T-bills at full equity-like drawdown.** Always Flat earns `+1.31%/yr` with `0.00%` drawdown; DQN averages `+2.31%/yr` (pooled `+2.36%/yr`) with `15.6%`–`24.3%` drawdowns, and three DQN seeds (`s2`, `s3`, `s9`) finish between `+1.17%` and `+1.47%/yr`.
4. **Seed dispersion highlights cherry-picking risk.** Individual-seed Sharpe spans `[+0.302, +0.556]` for PPO (only `s0` has 95% CI strictly above zero) and `[+0.010, +0.459]` for DQN (`0/10` with 95% CI > 0). Reporting a single lucky seed would substantially overstate performance.

## 3. Gross vs Net Decomposition (Cost Drag)

Adding daily trading costs (`{ETF}_cost`) back to each sleeve isolates timing skill before friction from the 2 bps cost drag:

| Series | Net Ann. Sharpe | Gross Ann. Sharpe | Net Alpha (ann.) | Gross Alpha (ann.) | Net Alpha Sharpe | Gross Alpha Sharpe | Annual Cost Drag |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PPO (pooled 10 seeds)** | `+0.418` | `+0.776` | `-1.39%` | `+0.78%` | `-0.439` | `+0.246` | `-2.16%` |
| **DQN (pooled 10 seeds)** | `+0.212` | `+0.645` | `-2.33%` | `+0.07%` | `-0.898` | `+0.026` | `-2.40%` |

- **DQN** has essentially zero skill even at zero transaction costs (`+0.07%/yr` gross alpha, `+0.026` gross alpha Sharpe, `5/10` seeds positive). Costs turn zero into `-2.33%/yr`.
- **PPO** shows a small, statistically weak pre-cost alpha (`+0.78%/yr`, `+0.246` gross alpha Sharpe — roughly a `1.0` t-statistic over 16.5 years), which is wiped out nearly three times over by its `2.16%/yr` cost bill.
- **Preview of Step 4 (`C` switch)**: simply setting transaction costs to zero shifts pooled Sharpe from `+0.418 → +0.776` (PPO) and `+0.212 → +0.645` (DQN) without changing a single position — illustrating why cost-free RL backtests look deceptively strong.

## 4. Per-ETF Breakdown (Mean Across 10 Seeds)

| ETF | Strategy | Ann. Sharpe | Ann. Return | Net Alpha | Gross Alpha | Alpha Sharpe | Exposure | Turnover/yr | Ann. Costs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SPY** | Buy & Hold | `+0.823` | `+14.99%` | — | — | — | `100.0%` | `0.1×` | `0.00%` |
| SPY | PPO (10-seed mean) | `+0.718` | `+10.65%` | `+0.95%` | `+2.96%` | `+0.114` | `62.6%` | `100.5×` | `2.01%` |
| SPY | DQN (10-seed mean) | `+0.482` | `+6.82%` | `-1.50%` | `+0.90%` | `-0.176` | `53.8%` | `120.3×` | `2.41%` |
| **TLT** | Buy & Hold | `+0.150` | `+2.46%` | — | — | — | `100.0%` | `0.1×` | `0.00%` |
| TLT | PPO (10-seed mean) | `-0.154` | `-0.98%` | `-2.89%` | `-0.60%` | `-0.384` | `54.5%` | `114.8×` | `2.30%` |
| TLT | DQN (10-seed mean) | `-0.235` | `-1.65%` | `-3.51%` | `-1.11%` | `-0.466` | `52.1%` | `119.9×` | `2.40%` |
| **GLD** | Buy & Hold | `+0.559` | `+9.33%` | — | — | — | `100.0%` | `0.1×` | `0.00%` |
| GLD | PPO (10-seed mean) | `+0.154` | `+2.46%` | `-3.23%` | `-1.11%` | `-0.412` | `56.4%` | `106.0×` | `2.12%` |
| GLD | DQN (10-seed mean) | `+0.188` | `+2.86%` | `-2.59%` | `-0.19%` | `-0.328` | `54.0%` | `120.4×` | `2.41%` |
| **DBC** | Buy & Hold | `+0.066` | `+0.95%` | — | — | — | `100.0%` | `0.1×` | `0.00%` |
| DBC | PPO (10-seed mean) | `+0.018` | `+0.77%` | `-0.36%` | `+1.86%` | `-0.042` | `52.3%` | `111.1×` | `2.22%` |
| DBC | DQN (10-seed mean) | `-0.089` | `-0.60%` | `-1.73%` | `+0.67%` | `-0.200` | `53.1%` | `119.6×` | `2.39%` |

Only PPO on `SPY` records a slightly positive net per-sleeve alpha (`+0.95%/yr`, alpha Sharpe `+0.114`), still trailing `SPY` Buy & Hold in Sharpe (`+0.718` vs `+0.823`) and CAGR (`+10.65%` vs `+14.99%`). On `TLT`, `GLD`, and `DBC` both algorithms are negative on net alpha; on `TLT` and `GLD` both are negative even before costs.

## 5. Sub-Period Behaviour (Pooled 10-Seed Series vs Buy & Hold)

| Period | Buy & Hold (Sharpe / CAGR / MaxDD) | PPO Pooled (Sharpe / CAGR / MaxDD) | DQN Pooled (Sharpe / CAGR / MaxDD) | Always Flat CAGR |
|---|---|---|---|---:|
| 2009-07 to 2019-12 (Post-GFC bull) | `+0.73` / `+6.39%` / `19.4%` | `+0.20` / `+1.50%` / `18.3%` | `+0.24` / `+1.62%` / `15.6%` | `+0.53%` |
| 2020 (COVID shock & rebound) | `+1.08` / `+14.99%` / `16.5%` | `+1.67` / `+14.90%` / `5.2%` | `+1.25` / `+9.74%` / `5.2%` | `+0.34%` |
| 2021 (Reopening & inflation) | `+1.60` / `+14.49%` / `3.9%` | `+1.35` / `+7.82%` / `3.7%` | `+0.46` / `+2.34%` / `3.8%` | `+0.03%` |
| 2022 (Rate-hike bear market) | `-0.72` / `-8.32%` / `18.0%` | `-0.59` / `-3.77%` / `11.3%` | `-1.49` / `-9.58%` / `11.7%` | `+1.97%` |
| 2023-01 to 2025-12 (High-rate bull) | `+0.97` / `+14.13%` / `7.9%` | `+0.80` / `+9.45%` / `4.8%` | `+0.41` / `+6.89%` / `5.3%` | `+4.68%` |

Both agents show lower drawdown during sharp selloffs (notably 2020: `5.2%` vs `16.5%`) primarily because their average market exposure is near 50%, not because they time regimes reliably: during the 2009–2019 decade they lag Buy & Hold by almost 5 percentage points per year, and in the 2022 bear market DQN loses more than Buy & Hold (`-9.58%` vs `-8.32%`).

## 6. Complete Per-Seed Honest Table (All 20 Logged Runs)

| Algo | Seed | Run ID | Ann. Sharpe | 95% CI (Ann.) | Alpha Sharpe | Alpha (ann.) | Ann. Return | Ann. Vol | Max DD | Beta | Exposure | Turnover | Ann. Costs |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | 0 | `20261210T133743508629Z_honest_PPO_s0` | `+0.556` | `[+0.071, +1.042]` | `-0.075` | `-0.30%` | `+4.89%` | `6.64%` | `13.77%` | `0.567` | `56.7%` | `108.6×` | `2.17%` |
| PPO | 1 | `20261210T133744014789Z_honest_PPO_s1` | `+0.393` | `[-0.089, +0.874]` | `-0.295` | `-1.21%` | `+3.75%` | `6.62%` | `20.05%` | `0.552` | `56.0%` | `109.0×` | `2.18%` |
| PPO | 2 | `20261210T140836627374Z_honest_PPO_s2` | `+0.414` | `[-0.070, +0.899]` | `-0.270` | `-1.11%` | `+3.85%` | `6.49%` | `17.17%` | `0.553` | `56.2%` | `107.8×` | `2.16%` |
| PPO | 3 | `20261210T155825383225Z_honest_PPO_s3` | `+0.356` | `[-0.128, +0.840]` | `-0.400` | `-1.66%` | `+3.53%` | `6.70%` | `20.12%` | `0.579` | `57.5%` | `105.5×` | `2.11%` |
| PPO | 4 | `20261210T162953938209Z_honest_PPO_s4` | `+0.302` | `[-0.183, +0.787]` | `-0.462` | `-1.89%` | `+3.12%` | `6.56%` | `17.99%` | `0.552` | `56.4%` | `107.7×` | `2.15%` |
| PPO | 5 | `20261210T170133130488Z_honest_PPO_s5` | `+0.368` | `[-0.116, +0.852]` | `-0.366` | `-1.51%` | `+3.60%` | `6.66%` | `16.56%` | `0.565` | `56.7%` | `108.0×` | `2.16%` |
| PPO | 6 | `20261210T184709886396Z_honest_PPO_s6` | `+0.314` | `[-0.169, +0.798]` | `-0.470` | `-1.92%` | `+3.19%` | `6.53%` | `24.98%` | `0.566` | `56.2%` | `110.7×` | `2.21%` |
| PPO | 7 | `20261210T192028509448Z_honest_PPO_s7` | `+0.367` | `[-0.117, +0.852]` | `-0.374` | `-1.51%` | `+3.57%` | `6.58%` | `15.72%` | `0.558` | `56.5%` | `106.2×` | `2.12%` |
| PPO | 8 | `20261210T195307394328Z_honest_PPO_s8` | `+0.370` | `[-0.114, +0.855]` | `-0.383` | `-1.51%` | `+3.63%` | `6.73%` | `24.59%` | `0.576` | `57.0%` | `107.5×` | `2.15%` |
| PPO | 9 | `20261210T211646273654Z_honest_PPO_s9` | `+0.402` | `[-0.082, +0.885]` | `-0.303` | `-1.21%` | `+3.72%` | `6.34%` | `23.03%` | `0.550` | `55.3%` | `110.0×` | `2.20%` |
| DQN | 0 | `20261210T152849436573Z_honest_DQN_s0` | `+0.117` | `[-0.366, +0.600]` | `-0.709` | `-2.82%` | `+1.87%` | `6.57%` | `23.28%` | `0.543` | `54.0%` | `119.6×` | `2.39%` |
| DQN | 1 | `20261210T160024514100Z_honest_DQN_s1` | `+0.267` | `[-0.216, +0.751]` | `-0.455` | `-1.84%` | `+2.85%` | `6.39%` | `23.97%` | `0.523` | `52.9%` | `122.3×` | `2.45%` |
| DQN | 2 | `20261210T163138853181Z_honest_DQN_s2` | `+0.010` | `[-0.473, +0.493]` | `-0.834` | `-3.45%` | `+1.17%` | `6.44%` | `23.40%` | `0.525` | `53.0%` | `120.8×` | `2.42%` |
| DQN | 3 | `20261210T181847328427Z_honest_DQN_s3` | `+0.055` | `[-0.428, +0.538]` | `-0.720` | `-2.92%` | `+1.47%` | `6.22%` | `15.80%` | `0.501` | `53.5%` | `120.4×` | `2.41%` |
| DQN | 4 | `20261210T185035109189Z_honest_DQN_s4` | `+0.193` | `[-0.292, +0.677]` | `-0.540` | `-2.24%` | `+2.35%` | `6.30%` | `24.26%` | `0.515` | `52.9%` | `118.6×` | `2.37%` |
| DQN | 5 | `20261210T192333446948Z_honest_DQN_s5` | `+0.296` | `[-0.189, +0.781]` | `-0.405` | `-1.66%` | `+3.01%` | `6.30%` | `18.74%` | `0.515` | `52.5%` | `119.1×` | `2.38%` |
| DQN | 6 | `20261210T204757586751Z_honest_DQN_s6` | `+0.272` | `[-0.211, +0.754]` | `-0.443` | `-1.84%` | `+2.88%` | `6.40%` | `16.56%` | `0.517` | `53.3%` | `119.9×` | `2.40%` |
| DQN | 7 | `20261210T214040682475Z_honest_DQN_s7` | `+0.120` | `[-0.364, +0.603]` | `-0.706` | `-2.82%` | `+1.89%` | `6.45%` | `16.96%` | `0.523` | `52.1%` | `119.8×` | `2.40%` |
| DQN | 8 | `20261210T221258234618Z_honest_DQN_s8` | `+0.459` | `[-0.024, +0.943]` | `-0.139` | `-0.58%` | `+4.12%` | `6.40%` | `15.84%` | `0.522` | `54.6%` | `120.3×` | `2.41%` |
| DQN | 9 | `20261210T232422790384Z_honest_DQN_s9` | `+0.056` | `[-0.428, +0.539]` | `-0.749` | `-3.12%` | `+1.47%` | `6.42%` | `23.23%` | `0.515` | `53.7%` | `119.6×` | `2.39%` |

### Per-Seed Summary Statistics

- **PPO**: Ann. Sharpe mean `+0.384` ± `0.070` (median `+0.369`, range `[+0.302, +0.556]`, `1/10` with 95% CI > 0); Alpha Sharpe mean `-0.340` ± `0.114` (`0/10` positive); Ann. Return mean `+3.69%`; MaxDD mean `19.40%`.
- **DQN**: Ann. Sharpe mean `+0.184` ± `0.139` (median `+0.156`, range `[+0.010, +0.459]`, `0/10` with 95% CI > 0); Alpha Sharpe mean `-0.570` ± `0.212` (`0/10` positive); Ann. Return mean `+2.31%`; MaxDD mean `20.20%`.

## 7. Cluster Development Pilot Runs (2008–2009 Dev Window)

Two single-seed pilot runs were logged before launching the honest grid to confirm end-to-end cluster compatibility:

- `20261210T124818387258Z_dev_PPO_s0` (PPO s0): Ann. Sharpe `-0.170`, Ann. Return `-1.00%`, MaxDD `20.23%`, Turnover `117.8×`.
- `20261210T130222752636Z_dev_DQN_s0` (DQN s0): Ann. Sharpe `-0.245`, Ann. Return `-1.85%`, MaxDD `15.43%`, Turnover `118.1×`.
