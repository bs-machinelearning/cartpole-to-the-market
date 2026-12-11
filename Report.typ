#set document(
  title: [From CartPole to the Market: How Much Edge Survives?],
)

#set page(
  paper: "a4",
  columns: 2,
  margin: (
    left: 5.5em,
    right: 5.5em,
    top: 6em,
    bottom: 6em,
  ),
  numbering: "1",
)

#set heading(numbering: "1.1.")

#place(
  top + center,
  float: true,
  scope: "parent",
)[
  #align(center)[

    #title()
    #grid(
      columns: (1fr, 1fr, 1fr),
      gutter: 1em,
      align: center,
      [
        #link("https://github.com/christod01")[*Christina E. Christodoulou*]
      ],
      [*Alex*],
      [*Francesco*],
      [*Matte*],
      [*Stefan*],
    )

    #line(length: 100%)
  ]
]

#v(0.5em)
#align(center)[*Abstract*]

To be written last.

#v(1em)

= Introduction
// Lead: draft.

Deep reinforcement learning agents have been reported to
trade profitably after transaction costs. Zhang, Zohren
and Roberts (2019) train agents on 50 futures contracts
and report that their best agent (DQN) reaches an
annualised Sharpe ratio of 1.29 out of sample from 2011
to 2019, against 0.44 for the best trend-following rule
and 0.06 for buying and holding. Results of this kind
are usually produced by a backtest: the agent is trained
on past prices and then scored on a later stretch of the
same history. A backtest can overstate an edge in several
ordinary ways. Test data may leak into training through a
random rather than chronological split. Transaction costs
may be left out, which flatters agents that trade often.
The agent may see a price before it could have traded on
it. And when many versions of an agent are tried, the best
one will look good by luck alone
(Bailey and López de Prado, 2014).

This project asks how much of a trading agent's apparent
edge survives an honest evaluation. We train PPO and DQN
agents on four liquid ETFs (SPY, TLT, GLD and DBC) and
score them out of sample over 16.5 years of daily data,
using walk-forward splits, realistic costs, a cash rate
for days out of the market and a reporting protocol fixed
before any test result was seen. The main claim is tested
on the agent's alpha over buy-and-hold, after deflating
its Sharpe ratio for the number of configurations tried.
We then switch the three shortcuts back on, one at a time
and together, to measure how much apparent edge each one
creates.

The project is built in three stages. A control stage
checks that the agents learn on standard benchmarks
(CartPole and Acrobot). The honest stage trains and
scores the agents under the frozen protocol. The final
stage breaks the protocol on purpose and deflates the
results for the number of trials.

= Method
== Agents and the control stage

Before introducing financial market dynamics, we evaluate
Proximal Policy Optimization (PPO) and Deep Q-Network (DQN)
on the Gymnasium environments CartPole-v1 and Acrobot-v1.

PPO is an on-policy actor-critic algorithm using a clipped
policy objective. DQN is an off-policy value-based algorithm
using experience replay and a target network.

The control stage assesses whether the implementation can
learn effective policies in established benchmark environments
before introducing financial market dynamics.

Initial hyperparameters were adapted from RL Baselines3 Zoo.
The exact upstream commit used for the initial transcription
was not recorded.

#figure(
  table(
    columns: 4,
    inset: 3pt,
    table.header([*Env.*], [*Agent*], [*Steps*], [*Envs.*]),
    [CartPole], [PPO], [100k], [8],
    [CartPole], [DQN], [50k], [1],
    [Acrobot], [PPO], [1M], [16],
    [Acrobot], [DQN], [100k], [1],
  ),
  caption: [Nominal training budgets and parallel environments.],
)

Both DQN agents use two hidden layers of 256 units.
PPO Acrobot uses observation and reward normalization
during training.

Each main configuration is evaluated across ten training
seeds (0--9). Intermediate evaluations use ten episodes
in a separate environment. Final policies are evaluated
deterministically over 100 episodes.

A seed is classified as solved if its final mean return
is at least 475 for CartPole or -100 for Acrobot.
We report the mean and sample standard deviation across
training seeds, alongside the number of solved seeds.

== The market environment
// Env
== Data, walk-forward splits and embargo
// Data
== Metrics and baselines
// Eval: draft.

Each ETF is traded as its own sleeve. On every trading day
the agent holds the ETF (position 1) or cash (position 0).
A sleeve's daily log return from the environment, net of
costs, is converted to a simple return, and on days in
cash the sleeve earns the risk-free rate: the 3-month
Treasury bill yield (\^IRX), converted to a daily rate as
$(1 + y)^(1 slash 252) - 1$. A change of position costs
2 basis points. The headline series is the equal-weight
portfolio of all ETF sleeves across all ten training
seeds, rebalanced daily at no cost.

All Sharpe ratios are daily: the mean of the excess return
over the risk-free rate divided by its sample standard
deviation. Annualised values (multiplied by $sqrt(252)$)
are shown for display only. The 95% interval on a Sharpe
ratio uses the standard error that allows for skewness
and fat tails, the same one the Deflated Sharpe Ratio
uses. We also report yearly return and volatility,
maximum drawdown, turnover, exposure and costs paid.

The main-claim measure is alpha over buy-and-hold,
measured sleeve by sleeve. Each sleeve's daily excess
return is regressed on its own ETF's buy-and-hold excess
return over the whole test period, giving one beta per
sleeve. The sleeve's alpha series is its excess return
minus beta times the benchmark's excess return, and a
configuration's alpha series is the equal-weight average
across ETFs and seeds. A single beta against the
equal-weight buy-and-hold portfolio is not used, because
it would count a lasting tilt between ETFs as alpha. For
a long/flat agent a linear alpha partly absorbs good
timing into beta, so the test is conservative.

Three baselines run through the same environment, costs,
test windows and portfolio construction. Buy-and-hold is
always long and pays its entry cost once. Always-flat
holds cash and earns the risk-free rate. A random trader
keeps the agent's own positions but shifts them in time
by a random number of days within each test window, which
keeps the agent's turnover and exposure while breaking
any link with the prices.
== The three shortcuts and the factorial design
// Exp
== Reporting protocol and trial counting
// Lead, Eval: draft.

The reporting protocol was written and frozen before any
agent was scored on test data; the frozen version is
tagged `protocol-v1` in the repository. It fixes the
metrics, the baselines, the main claim, the rule for
counting trials and how each result may be described.
Debugging used only a development slice of data from
before the first test window.

Every run is recorded in a run log with its code commit,
configuration, seed, status and a fingerprint of the code
version, the data files (SHA-256 hashes) and the machine
it ran on. Runs are never deleted: a run later found to be
wrong is marked as buggy, stays in the trial count and
its fixed version counts as a new trial.

The Deflated Sharpe Ratio (Bailey and López de Prado,
2014) is the probability that the true Sharpe ratio
exceeds the highest Sharpe ratio expected by luck among
the configurations tried. The search family contains
every honest configuration ever scored; at the freeze it
held two, PPO and DQN (M = 2). The effective number of
independent tries is $hat(N) = rho + (1 - rho) M$, where
$rho$ is the average correlation between the
configurations' daily series. The spread of Sharpe ratios
across configurations has a floor of $1 slash (T - 1)$,
and the luck threshold is never allowed below zero. The
main claim is that the headline configuration's alpha
over buy-and-hold has a Deflated Sharpe Ratio of at least
0.95 at $hat(N)$; the value at M is reported as a
robustness check. With M = 2 the penalty for trying many
configurations is small, so we also show the Deflated
Sharpe Ratio at hypothetical N = 10, 50 and 100.

= Control results

== Benchmark performance

#figure(
  table(
    columns: 4,
    inset: 3pt,
    table.header([*Agent*], [*Mean*], [*SD*], [*Solved*]),
    table.cell(colspan: 4)[*CartPole*],
    [PPO], [492.66], [21.56], [9/10],
    [DQN], [268.84], [167.89], [2/10],
    [DQN tuned], [483.13], [36.48], [8/10],
    table.cell(colspan: 4)[*Acrobot*],
    [PPO], [-72.31], [3.27], [10/10],
    [DQN], [-85.01], [15.64], [9/10],
  ),
  caption: [Final evaluation results across ten seeds.
    SD denotes the standard deviation across training seeds.],
)

PPO solved nine out of ten CartPole seeds and all ten
Acrobot seeds. DQN solved nine out of ten Acrobot seeds,
but the original CartPole configuration exhibited
substantial instability.

#figure(
  image("img/ppo_cartpole.png", width: 100%),
  caption: [PPO learning curves on CartPole.],
)

#figure(
  image("img/dqn_cartpole.png", width: 100%),
  caption: [Original DQN learning curves on CartPole.],
)

#figure(
  image("img/ppo_acrobot.png", width: 100%),
  caption: [PPO learning curves on Acrobot.],
)

#figure(
  image("img/dqn_acrobot.png", width: 100%),
  caption: [DQN learning curves on Acrobot.],
)

== DQN CartPole stability investigation

The original DQN configuration occasionally reached the
maximum reward of 500 during training but subsequently
experienced substantial performance deterioration.

Two exploratory experiments with a larger training budget
of 100,000 timesteps produced final mean rewards of
20.21 and 9.43 on seed 0.

A controlled two-by-two hyperparameter investigation was
therefore conducted on seed 0, varying the learning rate
and target network update interval while holding the
remaining hyperparameters constant.

#figure(
  table(
    columns: 3,
    inset: 3pt,
    table.header([*LR*], [*Target interval*], [*Return*]),
    [0.0023], [10], [103.03],
    [0.0005], [10], [500.00],
    [0.0023], [1000], [95.49],
    [0.0005], [1000], [112.50],
  ),
  caption: [Exploratory hyperparameter results on seed 0.],
)

Reducing the learning rate alone from 0.0023 to 0.0005
produced the strongest result. This configuration was
subsequently evaluated across the remaining nine seeds,
and the baseline was repeated under the same training
conditions.

#figure(
  image("img/dqn_cartpole_reruns.png", width: 100%),
  caption: [DQN learning-rate comparison across ten seeds.
    Shaded regions represent one standard deviation across
    seeds, clipped to the feasible reward range.],
)

The reduced learning rate increased mean final reward from
268.84 to 483.13, an improvement of approximately 79.7%.
The standard deviation across seeds decreased from 167.89
to 36.48, while the solve rate increased from 20% to 80%.

These improvements were obtained without increasing the
training budget, network size or gradient-update frequency.

Seed 0 was used for hyperparameter selection and therefore
does not constitute independent validation. Across the
remaining nine seeds, the reduced learning-rate
configuration achieved a mean reward of 481.25 and solved
seven out of nine seeds.

The reduced learning-rate configuration is proposed for
the final control protocol, subject to team approval.

== Implications for the market stage

Both algorithms demonstrate the ability to learn effective
policies in benchmark environments. However, the DQN
experiments highlight the sensitivity of reinforcement
learning performance to hyperparameter selection and
random initialization.

Successful control-stage performance does not establish
financial profitability or robustness to transaction
costs, distribution shifts or backtest selection bias.
These questions are addressed separately in the market
experiments.


= Honest results
// Eval: out-of-sample equity curves against baselines, metrics table, random matched-turnover comparison.

= Decomposition
// Exp, Eval: effect of each shortcut and interactions, with intervals.

= Deflation
// Eval: raw Sharpe ratio next to the Deflated Sharpe Ratio, at both N-hat and M.

= Limitations
// Lead: one market, data coverage, cost assumptions, rough correction for correlated trials.

= Conclusion
// Lead, written last.
