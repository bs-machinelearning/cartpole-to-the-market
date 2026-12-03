# DQN CartPole Stability Investigation

## Motivation

The original DQN configuration exhibited substantial
training instability. Policies occasionally achieved the
maximum reward of 500 but subsequently deteriorated.

## Experimental design

A 2x2 hyperparameter investigation was conducted using
seed 0, varying the learning rate and target network
update interval while holding other parameters constant.

| Learning rate | Target update interval | Final reward |
|---|---:|---:|
| 0.0023 | 10 | 103.03 |
| 0.0005 | 10 | 500.00 |
| 0.0023 | 1000 | 95.49 |
| 0.0005 | 1000 | 112.50 |

The reduced learning rate was selected for further
evaluation.

## Multi-seed evaluation

The original and reduced learning rate configurations
were evaluated across seeds 0-9, using a training budget
of 50,000 timesteps and 100 final evaluation episodes
per seed.

| Metric | Baseline | Reduced learning rate |
|---|---:|---:|
| Mean reward | 268.84 | 483.13 |
| Standard deviation across seeds | 167.89 | 36.48 |
| Solved seeds | 2/10 | 8/10 |

Reducing the learning rate improved mean final reward
by 79.7% and reduced variability across seeds by 78.3%.

## Limitations

Seed 0 was used for hyperparameter selection and is
therefore not an independent validation seed.

Across the remaining nine seeds, the reduced learning
rate configuration achieved a mean reward of 481.25
and solved seven out of nine runs.

The configuration did not solve every seed. Furthermore,
intermediate evaluations occur during training rollouts,
whereas final evaluations occur after the final gradient
updates.

## Conclusion

Reducing the learning rate from 0.0023 to 0.0005
substantially improved DQN CartPole performance under
the tested experimental conditions.

We propose retaining this configuration for the final
protocol, subject to team approval.

## Reproducibility

Baseline configuration:
config_dqn_cartpole_stable.json

Improved configuration:
config_dqn_cartpole_lr_test.json

Results:
results/run_log.csv

Figure:
img/dqn_cartpole_reruns.png
