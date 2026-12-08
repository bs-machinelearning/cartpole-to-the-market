<!-- Frozen copy of the Reporting Protocol tab of the project Google Doc, exported on 8 Dec 2026 for the freeze on Wednesday 9 Dec 2026 (version 1.0, git tag protocol-v1). The Google Doc stays the working copy; any change after this freeze is listed in its Freeze section with its date and counts as an extra trial. -->

# Reporting Protocol

The rules of our test, written down before we see any results. Each owner writes their part in their section below before the Sunday meeting, and the whole protocol is frozen on 9 Dec (see Freeze); any later change counts as an extra trial.

## Data

Owner: Data

We use one representative ETF for each of four asset classes: SPY for broad US equities, TLT for long-term US Treasury bonds, GLD for gold, and DBC for broad commodity futures. QQQ, IWM and EFA were excluded to reduce equity concentration and make room for other asset classes. Selection was made without comparing strategy returns. DBC includes some gold exposure.

The common daily sample runs from 6 February 2006 to 31 December 2025. The start is determined by the first DBC observation in the frozen Yahoo snapshot. Yahoo Finance data downloaded through yfinance are preserved with adjusted closing prices and corporate-action fields. All seven ETFs considered passed the calendar and price-quality checks.

Stooq cross-checks have been completed for SPY, TLT, GLD and DBC. Stooq omits 17 February 2011 in all four comparisons. Price and return discrepancies remain documented in the GitHub audit files. Independent evidence supports Yahoo on three investigated SPY dates and on 21 August 2008 for GLD. Some discrepancies remain unexplained; the cross-checks do not independently validate every observation. No original prices were overwritten or missing prices filled.

Frozen snapshots of Yahoo’s ^IRX quotes and FRED DTB3 are saved alongside their comparison. Risk-free conversion, forward-filling and timing follow the agreed rules in Metrics.

The ETF set and Yahoo as the primary source have been confirmed. The documented source discrepancies have been reviewed and accepted with a robustness check: Evaluation will re-score the final agents’ saved positions using Stooq prices and report both results, as specified in Metrics.

## Train/test splits

Owner: Data

Rolling walk-forward evaluation uses 756 trading sessions for training, a confirmed 20-trading-session gap, and six calendar months for testing. The window advances by six months, with test blocks covering January–June and July–December. The gap matches the environment’s 20-trading-day observation window.

The proposed four-ETF sample produces 33 non-overlapping test blocks, from 1 July 2009 to 31 December 2025, covering 4,152 test sessions. The 2008 crisis is included in training but falls before the first test block.

All preprocessing must be fitted on each training window only. Test data must not influence training or model selection. Features must use only information available at the decision time. Development checks run only on data before the first test block (1 July 2009) and use 252 training sessions instead of 756, because the data before that date are too short for a full 756-session window; they are never reported as results.

The alternative configurations produce 25 test blocks for the original five ETFs from 2010, 39 from 2003, 36 with GLD added, and 33 with both GLD and DBC added. These counts confirm the estimates.

## Environment

Owner: Env. From the environment proposal (2. Market Environment/protocol\_proposal.md, 16 Nov). Each value comes with its reason.

| **Item** | **Value** |
|---|---|
| Observation window | 20 trading days |
| What the agent sees | The last 20 daily log returns, shown in percent, plus its current position. Nothing else |
| Actions | Flat (0) or long (1) |
| Base cost | 2 bps per change of position between flat and long: 1 bp fee + 1 bp half-spread (1 bp = 0.01%). A half-step in the side check costs 1 bp |
| Cost sweep | 0, 1, 2, 5, 10 and 20 bps |
| Units | Daily log returns inside the environment, net of costs. Metrics turns them into simple returns, adds the T-bill rate on flat days and averages across ETFs |
| Timing | Decide at the close of day t, earn the return from t to t+1 |

#### Why these values

  - **Observation window of 20 days.** About one trading month, and the plan's example. The gap between training and testing must be at least this long, so a short window wastes less data at every fold. It was not chosen by trying values on the data.
  - **Long or flat.** Our choice, not the project brief's: the shortest list of actions PPO and DQN can use, and a long/short result follows from the same positions (see Limitations).
  - **Base cost of 2 bps.** 1 bp half-spread plus 1 bp fee: what one cent of quoted spread and Interactive Brokers' fixed fee of 0.005 USD a share come to on a 50 USD share. On the unadjusted closing prices of the test period the same yardstick gives a median of about 0.4 bps for SPY, 0.85 for TLT, 0.7 for GLD and 4.5 for DBC, 1.6 bps on average across the four (2. Market Environment/cost\_yardstick.py). So 2 bps is about right for a portfolio that trades the four equally often, high for SPY, TLT and GLD, and low for DBC (see Limitations).
  - **Cost sweep.** 0 bps shows the result before costs. It is the accounting part of the zero-cost shortcut, not the shortcut itself, which also trains at zero cost (cell C in Break-it). 1 and 2 bps are realistic for SPY, TLT and GLD, 5 bps is the realistic level for DBC, and 10 and 20 bps show how fast an edge disappears (20 is the level Zhang, Zohren and Roberts trained at).
  - **Returns in percent.** Daily returns are tiny numbers for a neural network. Multiplying by 100 is a fixed constant, not fitted to data, so it cannot leak information. On a synthetic market the agents learned sooner with it.
  - **{0, ½, 1} side check.** Recommended: yes. The environment already supports it (half=True, with its own tests), and actions 0 and 1 are unchanged. The third action holds half of wealth in the asset and half in cash: its reward is the exact log return of that holding, a half-step costs 1 bp, and bringing the holding back to half after each day's move is not charged (about 1 bp a year if the agent were always at half). The cost is compute: PPO and DQN are trained a second time for every honest run, 2,640 more trainings, which doubles the honest compute. It is counted as set out in Planned configurations: its own Deflated Sharpe Ratio uses M = 4, and it stays out of the search family.
#### Alternatives set aside

  - **A 60-day window, as in Zhang et al.** It would need a 60-day gap, removing about three months at every fold.
  - **A base cost of 5 or 10 bps.** It would settle the honest result by assumption; both levels are in the sweep anyway.
  - **A cost that changes over time or from one ETF to another.** One more modelling choice to defend. A cost that follows the price also needs price levels the environment does not otherwise use; for DBC the sweep already shows 5 bps.
  - **Extra features such as volatility-scaled returns or MACD.** Each is one more thing to choose and one more place for leakage; adding one later is a recorded trial.
#### Limitations to state in the report

  - The 2 bps are held constant over the whole period and across the four ETFs. By the yardstick behind them, the average of the four moved between 1.2 and 2.8 bps and was above 2 bps on 29% of the test days, almost all between 2015 and 2020, when DBC's price was lowest: those are the years the constant flatters.
  - DBC traded near 22 USD over the test period, so by the same yardstick a change of position costs it about 4.5 bps (between 3 and 9.5). Its results at 2 bps are flattered; the realistic level for it is the 5 bps point of the sweep, where the agent is still the one trained at 2 bps.
  - The yardstick itself is rough. The per-share fee holds for orders of 200 shares or more; a smaller order pays Interactive Brokers' minimum of 1 USD, which is 2 bps on a 5,000 USD order. One cent is the smallest quoted spread the rules allowed, not a measured one, and spreads before 2013 were not checked.
  - No market impact: trades fill at the same close the decision is based on.
  - Shorting is left out because it adds nothing new to learn. A long/short position is 2p − 1, so its daily simple return in excess of the T-bill rate is twice the long/flat one minus buy and hold's: a long/flat agent is half buy and hold plus half a long/short trader. This takes a short seller who earns the T-bill rate on the proceeds of the sale, pays no fee to borrow the shares and is brought back to fully short at each close at no cost. Trading costs do not change it, because the long/short trader pays twice per change; only buy and hold's single entry cost does. Buy and hold has no alpha against itself, so the long/short alpha is twice the long/flat alpha and its alpha series has the same Sharpe ratio: the main claim gives the same answer for both. In the positions it can take, what the agent lacks compared with Zhang et al. is a neutral middle position and position sizing; the {0, ½, 1} side check tests the first. The long/short result is reported as the long/short view in Metrics.

**Eval review (4 Dec).** trading\_env.py and its tests were checked against this section. The timing rule matches the table: the step that earns the return from close t to close t+1 sees only the 20 returns up to day t and the current position, and its reward is position × return − cost × change in position. The leakage tests rewrite every return from the traded day onwards, and every return after the window, and the observations do not change. An independent check run end to end on the real SPY prices, through daily\_log\_returns and the environment, gives the same result: each day earns log(P(t+1) / P(t)); changing any price after the close of day t leaves the observation used at that close unchanged; the first test day sees only the 20 returns before the window; and two test windows with the position carried over equal one window. Two notes for the harness: the environment steps over any day not listed in days, so each test window must list its trading days without gaps; and it cannot tell which days are training, gap or test, so the windows have to be built correctly before they reach it. The cost is subtracted in log units (c rather than −log(1 − c)), a difference of about 2 × 10⁻⁸ per trade at 2 bps.

## Training

Owner: RL

The control matrix uses seeds 0–9 for each algorithm/environment pairing. Each final model is evaluated deterministically for 100 episodes in a separate environment. The acceptance thresholds are a median seed score of at least 475 for CartPole and at least −100 for Acrobot.

The original DQN CartPole result does not meet the threshold: 2 of 10 seeds scored at least 475, and the median was 233. The later 100,000-step exploratory runs also did not meet it. These runs remain in the log and are not replacements for the original results.

Outcome: the Zoo settings were rerun on 10 seeds and gave the same median of 233, so the failure reproduces. A two-by-two check on seed 0 then showed that lowering the learning rate from 0.0023 to 0.0005 removes the instability. With it, 8 of 10 seeds reach 475 and the median is 500, so the control checkpoint is met with the 475 threshold unchanged. Seed 0 was used to choose the setting, so it is not an independent check; on seeds 1–9 alone, 7 of 9 are solved. No checkpoint selection was used, and every run, including the failed ones, remains in the log.

Market Training Budget:

Week 4 compute check. Timed one full fit per algorithm on SPY, seed 0, in the final development window. It used 252 training sessions, a 20-session embargo and 124 evaluation sessions ending 30 June 2009. On an Apple M5 CPU with one PyTorch thread, PPO took 10.844 s for 102,400 steps and DQN took 43.473 s for 100,000 steps. Timing covers model setup and fitting.

Primary grid: 10 seeds × 4 ETFs × 33 windows = 1,320 fits per algorithm, or 2,640 total. The projected serial training time is 19.92 hours. Including the {0, ½, 1} check gives 5,280 fits and approximately 39.83 hours at equal fit times. Allow extra time for evaluation, scoring, I/O and worker contention. The scorer already handles half positions; only the harness still needs the half-position option, and only if the optional side check runs.

Use that benchmark to confirm whether the planned budget fits. If it does not, the cuts in If compute is short (Break-it) apply by their dated rule; the 10-seed honest cell is always kept. Freeze the final per-run training budget and hyperparameters before scoring any test windows.

Record the algorithm, hyperparameters, training steps, reward scaling, seed and code revision for each market run. The settings and benchmark script are in 3. Honest Evaluation on GitHub (main, commit 083d010). Every market run records the exact code commit it used in the run log; a later code change that alters results raises code_version and counts as a new trial (see Rule for counting trials). The market settings use the repository’s Acrobot control configurations as their starting point. RL Baselines3 Zoo v2.9.2 commit 61956d90d9f8ac126043ed4024efa12a462d97e1 is the pinned reference snapshot. The exact Zoo revision used when transcribing the original controls was unrecorded.

For the CartPole DQN control runs, the learning rate is set to 0.0005 rather than the 0.0023 value in the RL Baselines3 Zoo configuration. In our initial hyperparameter check on seed 0, holding other settings fixed, 0.0005 yielded the highest average return of 500, compared to 103.03 under 0.0023.

Market settings for the freeze. Fit a fresh Stable-Baselines3 MLP with one environment per algorithm, ETF, seed and window. Use seeds 0–9 and the environment’s percent log returns and current position directly in training and evaluation. Disable VecNormalize. Both learners receive 100 × the net log-return reward after transaction costs during training. Evaluation records returns and costs in their original log-return units. Test actions are the greedy action (predict(deterministic=True)) for both PPO and DQN. Request 100,000 steps per fit. PPO completes 25 full rollouts (102,400 steps) and DQN completes 100,000 steps. PPO uses n\_steps=4096, batch\_size=64, learning\_rate=0.0003, clip\_range=0.2, gae\_lambda=0.94, gamma=0.99, n\_epochs=4 and ent\_coef=0.0. The rollout collects 4,096 transitions, the same count as 16 × 256, and can span repeated passes through the training window. DQN uses learning\_rate=0.00063, batch\_size=128, buffer\_size=50,000, learning\_starts=0, gamma=0.99, target\_update\_interval=250, train\_freq=4, gradient\_steps=−1, exploration\_fraction=0.12, exploration\_final\_eps=0.1 and two 256-unit hidden layers. Other settings use the Stable-Baselines3 2.9.2 defaults.

## Metrics

Owner: Eval. How every strategy is scored, the agent and the baselines alike. All calculations use daily values; yearly figures are for display only.

### Main score

  - **Portfolio return.** The headline series is the equal-weight portfolio across all ETFs, averaged across seeds, after costs. Each sleeve's daily log return from the environment is converted to a simple return, R = exp(r) − 1, because only simple returns can be averaged across assets. With cash, a sleeve's daily return is R = exp(r) − 1 + (1 − pos) × rf, since the environment's r contains no interest. Seeds and ETFs are combined with equal weights, rebalanced daily.
  - **Cash earns interest.** On days the agent is out of the market, its money sits in cash and earns interest, like a savings account. The rule below says how the quoted yearly T-bill rate becomes a daily return, and which day's rate counts for which day. On flat days a strategy earns the risk-free rate: the 3-month T-bill (^IRX via yfinance, cross-checked with FRED DTB3), frozen alongside the prices, converted to a daily rate as (1 + y)^(1/252) − 1, with y in decimals (^IRX is quoted in percent, so it is divided by 100 first). The rate is filled forward over bond-market holidays, not intersected with the ETF dates. Training keeps a rate of 0; that is part of the algorithm. The rate quoted at the close of day t applies to cash held from t to t+1, with no extra delay; it is known at decision time, the same timing rule as prices.
  - **Sharpe ratio.** Daily Sharpe = mean(R − rf) / std(R − rf), with the sample standard deviation. Yearly Sharpe = daily × √252, for display only.
  - **Uncertainty.** A 95% interval on the headline alpha Sharpe ratio (the main-claim measure, see Baselines) and on the headline excess-return Sharpe ratio, using the same standard error as the Deflated Sharpe Ratio (which allows for skewness and fat tails), plus the lag-1 autocorrelation of daily returns.
### Other measures

  - Yearly return (geometric) and yearly volatility.
  - Maximum drawdown: the largest fall in wealth from a previous peak.
  - Turnover: position changes per year, measured per sleeve and averaged over seeds and ETFs; the entry at the start of the record counts as one.
  - Exposure: the average position, i.e. the share of the time invested.
  - Costs paid per year.
  - Alpha and beta against buy-and-hold, measured sleeve by sleeve. Each ETF sleeve's daily excess return is regressed on that ETF's own buy-and-hold excess return over the whole out-of-sample record, which gives one beta per sleeve. A sleeve's alpha series is its excess return minus its beta × that ETF's buy-and-hold excess return, and a configuration's alpha series is the equal-weight average of its sleeves' alpha series, across ETFs and seeds. The reported alpha is the mean of that series and the reported beta the average of the sleeve betas. A single beta against the equal-weight buy-and-hold portfolio is not used, because it would count a lasting tilt between ETFs (for example, usually long SPY and flat on DBC) as alpha.
  - Skewness and kurtosis (not excess) of daily returns, needed for the Deflated Sharpe Ratio.
### Cost levels

  - Headline cost: 2 bps per position change. The sweep (0, 1, 2, 5, 10, 20 bps) changes the test cost only: agents are trained at 2 bps and not retrained, and the baselines are run at every level too.
### Reported, never used to choose

  - Per-ETF results, and the spread of Sharpe ratios across seeds (each seed's own equal-weight portfolio). The seed spread shows training variability, not sampling uncertainty.
  - Long/short view. The agent's saved positions are also scored as a long/short strategy, short wherever it was flat (position 2p − 1), with no retraining and twice the cost per change. It is not counted as a trial, is reported next to the main result and is never used to choose.
### Assumptions

  - **Continuous record.** The test windows run as one continuous record: positions carry over between windows, and buy-and-hold pays its entry cost once. Using the 20 days before a window as the first observation is not leakage.
  - **Gap.** Between each training window and its test window we skip 20 trading days. The gap is a conservative margin, kept because the project description asks for an embargo: with one-day rewards no training reward uses a test-period return, so a gap of 0 would not leak. The 20-session gap equals the observation window k, so no test observation uses a training-period return either. If k changes, the gap changes with it.
  - **Common dates.** Only dates on which every ETF trades are used; the number of dropped dates is reported.
  - **Rebalancing is free.** Keeping equal weights between ETFs costs nothing. It is a few bps a year and affects every strategy the same way.
  - **Units check.** Always long at zero cost must reproduce each ETF's own daily return exactly. Costs are entered in basis points (2); the environment refuses a decimal such as 0.0002.
  - **One-day delay check.** The agent and all baselines are also run with trades executed one day later (decide at the close of t, earn from t+1 to t+2). It shifts the saved positions by one day, with no retraining, and is not counted as a trial (an evaluation variant fixed in advance). This is the timing issue raised for Zhang et al.
  - **Stooq re-scoring check.** The final agents' saved positions and the baselines are also scored on Stooq prices instead of Yahoo, on the dates both sources share, with no retraining. It is an evaluation variant fixed in advance: not counted as a trial, reported next to the main result and never used to choose. If a result holds on one source but not the other, that is reported. Owner: Eval.
## Baselines (everyone)

Owner: All (written up by Eval). Every baseline runs through the same environment with the same costs, ETFs, test windows, continuous record and portfolio construction as the agent, and is scored with the metrics above.

### Main claim

**Main claim:** the agent has a real edge only if its alpha over buy-and-hold (per ETF sleeve, the sleeve's excess return minus its beta × that ETF's buy-and-hold excess return, averaged with equal weights; see Metrics) passes the Deflated Sharpe Ratio test at 0.95 or higher. All other comparisons are secondary and are reported whatever they show. A linear alpha partly absorbs good timing into beta, so for a long/flat agent this test is conservative; the report says so.

**Reading the results.** Only the main claim, at 2 bps, on Yahoo prices and with trades filled at the decision close, can support the claim of a real edge. If it passes, the report also states whether the Deflated Sharpe Ratio stays at 0.95 or higher with the one-day delay and on Stooq prices; if either falls below 0.95, the edge is reported as not robust to execution timing or to the data source. Every other result (per-ETF results, the other algorithm, other cost levels, the long/short view, the excess-return Deflated Sharpe Ratio and the random-trader test) is descriptive and is never described as evidence of an edge. The size of what survives is the headline alpha Sharpe ratio with its 95% interval (see Metrics), at 2 bps.

**Power:** with about 16.5 years of test data, an observed alpha Sharpe ratio of roughly 0.5 a year is needed to pass, so a failed test means "we can't tell", not "no edge".

### The baselines

  - **Buy and hold.** Long on every test day, entered once at the start of the record. Used for the main claim through alpha and beta.
  - **Always flat.** Earns the risk-free rate every day. Beating it means a positive excess return, which the Deflated Sharpe Ratio already tests, so it is reported, not tested separately.
  - **Trend rule (Sign(R)).** Considered, not used: it would answer whether RL beats a simple trend rule, which is not this project's question, and each extra baseline is one more comparison to read.
  - **Random trader (secondary).** In each draw, one random number of days between 21 and n − 21 is drawn for each test window, where n is the window's length, and the agent's own position history in that window is shifted in time by that number, wrapping around. The same shift is used for every ETF and every seed, so the shifted portfolio keeps the agents' alignment across seeds and ETFs; shifting each sleeve on its own would average that alignment away and make the baseline too easy to beat. Shifts of 20 days or less either way are excluded: a copy moved earlier would hold positions chosen after seeing the returns they earn, and a copy moved later is a near-copy of the agent; both would score too high. This keeps exactly the same time invested and almost exactly the same number of trades, and only breaks the link between timing and price moves. The shifted positions are combined into a portfolio exactly like the agent's. 1,000 draws with fixed seeds 0–999.
  - **Random-trader test.** In each draw, every configuration in the search family is shifted with that draw's shifts (the same shift per test window for every configuration, ETF and seed) and the highest daily excess-return Sharpe ratio is kept (partial runs left out), so the test is corrected for the number of tries in the same way as the Deflated Sharpe Ratio. The agents' side is the same statistic, the highest daily excess-return Sharpe ratio across the search family, so maximum is compared with maximum. p-value = (1 + number of draws at or above it) / 1001, and the test passes if p ≤ 0.05.
### What this needs from others

  - Env and RL: every run saves its daily positions, not just its returns, and the environment can start a test window from a given position, so the record is continuous.
  - Data: a frozen risk-free rate file alongside the prices.
## Break-it experiment - Owner EXP

### The three shortcuts

  - **Random split (R).** For each of the 33 test blocks the test days stay the same. The agent trains on 756 sessions drawn as 12 random chunks of 63 consecutive sessions from anywhere in the sample outside that test block, including after it, with no gap. Each chunk takes its 20-day observation history from the sessions just before it, even when they fall inside the test block. The chunk draw uses the run's seed. R changes training only; testing is the same as in the honest runs. The 12 chunks do not overlap one another or the test block, and each starts at least 20 sessions after the first return in the sample, so it has its 20-day history. They are drawn one at a time, uniformly among the start positions that still fit, with the run's seed. Each chunk is its own training episode, starting flat: the environment cycles through the chunks in date order, one per episode, and no position carries from one chunk to the next.
  - **Zero costs (C).** Costs are 0 in training and in testing.
  - **One-bar peek (P).** The observation also contains the return the position is about to earn, log\_returns[j], next to the usual 20 past returns (the environment's peek switch). P applies in training and in testing, as a real data bug would.
### The eight cells

Honest, R, C, P, RC, RP, CP and RCP. Everything else matches the honest runs: PPO and DQN at the settings frozen in Training, seeds 0–9, the four ETFs, the 33 test blocks, the continuous record, the equal-weight portfolio averaged across seeds, and the risk-free rate. The honest cell reuses the honest runs; nothing is retrained for it.

### Why R keeps the same test days

  - **Comparable cells.** Every cell is scored on the same 4,152 test sessions, so a difference between cells comes from the agent, not the period. The bootstrap below can resample the same days in every cell, and the baselines are identical in every cell without C.
  - **Leakage still gets in.** Training includes later years, and chunks next to a test block, or whose history falls inside it, see test-period prices.
  - **Limitation to state.** R changes two things at once: it lets later data into training, and it trains on a mix of periods from the whole 2006–2025 sample instead of the latest three years. Its effect is reported as random-split inflation including both, not as a bound on leakage alone.
### What is measured

  - **Outcome per cell. Two outcomes, both reported in full: the daily excess-return Sharpe ratio and the daily alpha Sharpe ratio over buy-and-hold (the main-claim measure), of the headline series at the cell's own test cost (2 bps, or 0 in C cells), for PPO and DQN separately.**
  - **Primary decomposition.** The simple effects against the honest cell, R − honest, C − honest and P − honest, on the daily alpha Sharpe ratio at the cell's own test cost, for PPO and DQN separately. P is a timing control and is expected to dominate. Which realistic shortcut supplies most of the inflation is answered by R against C: the larger simple effect, with the bootstrap interval of their difference.
  - **Secondary, exploratory.** Main effects (the average of the four cells with a shortcut on minus the four with it off), two- and three-way interactions, and total inflation (RCP minus honest) with its breakdown, on both outcomes. Main effects average over the cells where P is on, so they are not read as the effect of R or C alone.
  - **C in two parts.** The cost sweep's 0 bps point (trained at 2 bps, tested at 0) is the accounting part. The C cell minus that point is the behaviour part: how differently the agent trades once it learns that trading is free.
  - **Secondary, exploratory. The C cells re-scored at 2 bps. Only the planned PPO and DQN configurations go through the eight cells; any separate check such as {0, ½, 1} positions does not.**
### Uncertainty

  - **Bootstrap.** One moving-block bootstrap over test days with blocks of 21 sessions, the same resampled days in all eight cells, 10,000 draws with seed 0. The eight primary intervals (the three simple effects and the R − C difference, for each algorithm) are Bonferroni-adjusted 99.375% percentile intervals (1 − 0.05/8); a primary effect counts as larger than noise only when its adjusted interval excludes 0. Every other effect gets a 95% percentile interval from the same draws and is labelled exploratory.
  - **Seed spread.** Reported alongside as training variability, not sampling uncertainty, as in Metrics.
  - **No Deflated Sharpe Ratio.** The cells are not candidates for the headline, so none is computed inside the experiment family (see Rule for counting trials).
### Sanity checks, fixed before running

  - **P.** In the P cell, the daily excess-return Sharpe ratio of the headline series at 2 bps must be at least 0.189 (3.0 a year, shown for display only) for both PPO and DQN. If it is lower for either, stop: the pipeline has a timing bug. It is fixed, and every affected cell is re-run and logged, as set out under Bug fixes after seeing market results in Rule for counting trials.
  - **C.** Optional (see Optional checks in Rule for counting trials); reported, not acted on: for each algorithm, the Spearman correlation across the 40 ETF × seed sleeves (20 if the 5-seed cut applies) between the honest agent's turnover and the sleeve's gain in excess-return Sharpe ratio (C cell minus honest).
  - **R.** Optional, after the C check (see Optional checks in Rule for counting trials); reported, not acted on: the gain, shown by the distance from each test block to the nearest training chunk.
  - **A failed check.** Only a failed P check is treated as a bug. The C and R checks describe results; their outcome is never a reason to change code or redesign a cell.
### Baselines under shortcuts

  - **Buy and hold, always flat.** Unchanged under R and P; run at 0 bps under C.
  - **Random trader.** Built from each cell's own positions, as in Baselines.
### If compute is short

Eight cells × 2 algorithms × 10 seeds × 4 ETFs × 33 test blocks = 21,120 training runs, of which 2,640 are the honest cell. RL's week 4 timing decides whether it fits. Outcome (8 Dec): it fits. All eight cells take about 160 h serial (about 20 h per cell), which is about 32 h per person over five laptops, or about 8 h with 4 fits at once, so no cuts are planned. The cuts below start only by a dated rule, with three checkpoints: Sunday 3 January 2027 (the R, C and P cells), Sunday 10 January 2027 (the RC, RP, CP and RCP cells) and Wednesday 13 January 2027 (all eight cells). At each checkpoint, if fewer than 90% of that checkpoint's fits are logged as completed, the next cut not yet applied takes effect for every fit not yet run. If any cut is applied, the report says that the full 2 × 2 × 2 design, one of the project's success criteria, was not met. The cuts are fixed now, in this order, so nobody chooses them after seeing results:

  - **First cut.** 5 seeds (0–4) in the seven non-honest cells.
  - **Second cut.** PPO only in the non-honest cells.
  - **Third cut.** The single cells R, C and P only. The four paired cells (RC, RP, CP and RCP) are reported all together if all four are complete, and not at all otherwise.
## Rule for counting trials

Owner: Eval and Exp. Drafted on 17 Nov and revised after a second review, including the change on break-it runs.

### Why we count trials

If you try 50 versions of the agent and report the best one, one will look good just by luck, even if none of them is actually good. It is like 50 people each flipping a coin ten times: someone will probably get 8 heads.

At the end of the project, the Deflated Sharpe Ratio lowers our best result according to how many tries we made. This section fixes, before we see any results, what counts as one try and how the penalty is computed, so we cannot later pick whichever count makes us look best.

### What gets logged

Every scored run goes in results/run\_log.csv, whatever its status (completed, abandoned, crashed, buggy, control), and saves its daily positions and daily returns. Nothing is ever deleted.

### What counts as one trial

A trial is one unique combination of the config file (everything except the seed), the data file, and the code\_version field in the config. code\_version is raised whenever a change alters results; a regression test checks that a reference config reproduces its saved returns exactly, and if it does not, the version must be raised. Changing any of these makes a new trial, so nobody has to judge what counts. Examples: the algorithm and its settings (hyperparameters, training budget, discount factor, network architecture; recurrent PPO is a new algorithm), the observation window and features, the reward or action definition, the training cost, and the data choices (ETF list, sample period, window lengths, embargo).

  - **Seeds.** The seed list is fixed in the protocol (e.g. 0–9). Seeds are not separate trials, because we never pick among them: every result averages all seeds. A crashed run repeated with the same config and seed is not a new trial.
  - **ETFs.** Not separate trials, because the headline result is the equal-weight portfolio of all ETFs; we never pick the best ETF. Per-ETF results are shown, not selected.
  - **Bug fixes after seeing market results.** The buggy run stays in M (but out of V[SR] and ρ), and the fixed version counts as a new trial. This includes a timing bug found by the P sanity check after the honest cell has run: each honest configuration that is re-run is a new trial, so if PPO and DQN are both re-run, M goes from 2 to 4. The old rows stay in the run log with status buggy and are never deleted. A configuration with status buggy is never the headline. Re-run cells of the {0, ½, 1} side check and of the break-it experiment are flagged the same way; they do not change the search family's M.
  - **Debugging.** All debugging before the honest runs uses a development slice (data before the first test window). Any run scored on a test window counts. Rows from the development slice (environment TradingEnv-v0-dev, slice = development) belong to no family: they never enter M, V[SR] or ρ.
  - **Changes after the freeze.** A change that produces new scored runs adds every re-scored configuration; a change that produces no runs (e.g. a metric definition) adds one to M; it has no series, so it is left out of V[SR] and ρ.
#### How each part counts

The table below summarises which runs add to the count.

| **Run** | **Counts towards N?** | **Why** |
|---|---|---|
| Seeds (random starts) | No | Every result averages all seeds; we never pick among them |
| ETFs | No | The headline is the equal-weight portfolio of all ETFs; none is picked |
| Walk-forward windows | No | Every run uses all 33; a window is never dropped or chosen |
| Break-it cells | No (experiment family) | A designed experiment, never a candidate for the headline |
| Abandoned runs | Yes | Dropping them is the selection bias we measure; partial runs stay out of V[SR] and ρ |
| Baselines | No | Fixed in advance, not searched for |
| Test-cost sweep | No, as long as the headline cost is fixed in advance | Shown, not selected |
| Stooq re-scoring check | No | An evaluation variant fixed in advance; reported, never selected |
| Long/short view | No | Re-scores saved positions; reported, never selected |
| One-day delay check | No | An evaluation variant fixed in advance; re-scores saved positions; reported, never selected |
| {0, ½, 1} side check | No (outside the search family; its own Deflated Sharpe Ratio uses M = 4) | Optional and pre-registered: running it later adds no trials, skipping it costs nothing; never the headline |
| Tuning inside each training window | Yes. Not planned; if added after the freeze it is a new configuration | Tuning changes the algorithm, so the tuned version is a new trial |
| Bug fixes after seeing results | Yes | The buggy run stays in M but out of V[SR] and ρ; the fix is a new trial |
| CartPole and Acrobot runs | No | Not market strategies |
| Changes after the freeze | Yes | Every re-scored configuration, or one if nothing is re-run |

### Planned configurations and the headline agent

  - **Planned configurations.** PPO and DQN, each at the settings frozen in the Training section, so M = 2 at the start. Any configuration added later is a new trial. With M = 2 the selection penalty is negligible: the luck threshold SR₀ is 0 once N̂ is below about 1.28 and small above it. The inflation from trying many configurations is therefore not measured on our own runs. The report illustrates it instead, by computing the Deflated Sharpe Ratio of the headline alpha series at hypothetical N = 10, 50 and 100, with V[SR] at its floor of 1/(T − 1). No search arm is run. The probability of backtest overfitting (PBO via CSCV) is not computed (no-go, 8 Dec): with M = 2 there is nothing to rank.
  - **{0, ½, 1} side check.** PPO and DQN are also run with a third action, half in the asset and half in cash (the environment's half=True option), at the same settings, seeds and walk-forward. It is a separate check and never the headline: it stays out of the search family, and its own Deflated Sharpe Ratio uses SR\* = the higher alpha Sharpe ratio of its two configurations, with M = 4 and V[SR], ρ and N̂ computed from all four configurations (the two planned configurations plus these two). It is optional (see Optional checks).
  - **Optional checks.** Three pre-registered checks are optional and run only if time after the core grid (the eight break-it cells, the honest cell included), in this order: the {0, ½, 1} side check, then the C check and then the R check in Break-it's Sanity checks. Running them later is pre-registered and adds no trials; skipping them costs nothing and is not a change to the protocol.
  - **Headline agent.** The search-family configuration with the highest daily Sharpe ratio on its alpha series over buy-and-hold. Picking the best is allowed only because the Deflated Sharpe Ratio assumes exactly this selection and penalises it.
  - Both algorithms are reported, each with its Deflated Sharpe Ratio computed with the whole search family's N̂.
### Two families

The Deflated Sharpe Ratio corrects for picking the best of many candidates, so it is computed over the candidates only.

  - **Search family:** every honest-protocol configuration ever scored, except the {0, ½, 1} side check (see Planned configurations), abandoned ones included. M, N̂, the spread V[SR] and the correlation ρ come from this family only.
  - **Experiment family:** the break-it cells (random split, zero costs, one-bar peek). They are a designed experiment fixed in advance and never candidates for the headline, the same reason the baselines are not counted. They are logged and reported, but do not enter the Deflated Sharpe Ratio. Random-split runs are also tested on different days, and peek runs are not draws from the same distribution. This replaces the earlier rule of counting them in N but not in the spread.
  - **Prediction-market track:** no-go (8 Dec), out of scope for the deadline.
### Computing the Deflated Sharpe Ratio

  - **One series per configuration.** Every input comes from the same series: the equal-weight ETF portfolio averaged across seeds, after costs, in excess of the risk-free rate (see Metrics). SR\*, skewness and kurtosis (not excess; scipy fisher=False) come from the headline configuration's series, and V[SR] and ρ from the same series of every configuration in the search family. For the main claim, the same is done on each configuration's alpha series over buy-and-hold (built sleeve by sleeve and averaged, as in Metrics).
  - **M** is the number of configurations in the search family: the harshest count.
  - **N̂** = ρ + (1 − ρ) × M is the effective number of different tries, with ρ the average correlation between configurations, computed on the dates they share. A negative ρ is set to 0, so N̂ never exceeds M.
  - **Luck threshold never below zero.** SR₀ = max(0, formula). Without this, with N̂ below about 1.28 the threshold turns negative and deflating would make a result look better.
  - **The spread has a floor.** V[SR] = max(variance across configurations, 1/(T − 1)), at every size. 1/(T − 1) is the variance of a Sharpe ratio when the true Sharpe is zero. The floor stops a few similar configurations from shrinking the threshold; N̂ already gives credit for their similarity, so it is not counted twice.
  - **Partial runs.** Abandoned runs with only some test blocks count in M but are left out of V[SR] and ρ; the number left out is reported.
  - **Series that do not vary.** If a configuration's series has zero variance (for example an agent that is always flat), its Sharpe ratio is set to 0 for V[SR], it is left out of ρ, and it still counts in M.
### Decision rule

  - N̂ decides, with a cut-off of 0.95. The Deflated Sharpe Ratio at M is reported as a robustness check. N̂ is an estimate, not a guaranteed lower bound.
  - Main claim (see Baselines): the Deflated Sharpe Ratio of the agent's alpha over buy-and-hold. The Deflated Sharpe Ratio of excess returns over cash is reported as secondary.
### Units

All Sharpe ratios are daily, not annualised, both in the run log and in the Deflated Sharpe Ratio. Mixing daily and annualised numbers is the easiest way to get a nonsense result.

## Freeze

Owner: Leader. The date, the version and the commit where the frozen protocol is saved in the repo. From then on, every change is written down with its date and counts as an extra trial (see the rule above).

**Freeze plan (set 30 Nov, updated 9 Dec).** The freeze moved from Sunday 6 December to Tuesday 8 December, because the market training settings (see Training) were only settled on 7 December and belong in the frozen protocol, and then to Wednesday 9 December, because an independent review on 8 December led to changes in Training, Metrics, Baselines, Rule for counting trials and Break-it, including the cuts in If compute is short. Every section is signed off by its owner before the freeze. No test window was scored before the freeze; only the development slice (data before the first test window) was used. The training budget was fixed from the Week 4 timing (see Training and If compute is short). DQN on CartPole passes (median 500 with learning rate 0.0005; see Training).

**Frozen on Tuesday 8 December 2026, version 1.0.** The frozen text is saved in the repo as 3. Honest Evaluation/reporting\_protocol.md, git tag protocol-v1. Every later change is listed below with its date and counts as an extra trial (see Rule for counting trials).
