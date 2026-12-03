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
// Lead: the claim we test (Zhang, Zohren and Roberts, 2019), why backtests mislead, our question.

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
// Eval
== The three shortcuts and the factorial design
// Exp
== Reporting protocol and trial counting
// Lead, Eval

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
