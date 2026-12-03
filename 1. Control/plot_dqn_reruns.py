import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

configs = {
    "config_dqn_cartpole_stable.json": "Baseline (LR = 0.0023)",
    "config_dqn_cartpole_lr_test.json": "Reduced LR (LR = 0.0005)",
}

results = {name: {} for name in configs}

with (ROOT / "results/run_log.csv").open() as f:
    for row in csv.DictReader(f):
        name = Path(row["config"]).name

        if (
            name in configs
            and row["status"] == "control"
            and row["date"] == "2026-12-03"
        ):
            results[name][int(row["seed"])] = json.loads(
                row["other_metrics"]
            )

fig, ax = plt.subplots(figsize=(10, 6))

for name, label in configs.items():
    curves = []

    for seed, metrics in sorted(results[name].items()):
        path = ROOT / metrics["learning_curve_path"]
        df = pd.read_csv(path)

        curves.append(
            df.set_index("timesteps")["mean_reward"]
        )

    if len(curves) != 10:
        raise ValueError(f"{name}: expected 10 seeds")

    data = pd.concat(curves, axis=1, join="inner")

    mean = data.mean(axis=1)
    std = data.std(axis=1)

    line, = ax.plot(
        mean.index, mean,
        linewidth=2, label=label
    )

    ax.fill_between(
        mean.index,
        np.maximum(mean - std, 0),
        np.minimum(mean + std, 500),
        alpha=0.15,
        color=line.get_color()
    )

ax.axhline(
    475, linestyle="--", color="gray",
    label="Solved threshold (475)"
)

ax.set_xlabel("Training timesteps")
ax.set_ylabel("Mean evaluation reward")
ax.set_title("DQN CartPole: Learning Rate Comparison")
ax.set_ylim(0, 520)
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

output = ROOT / "img/dqn_cartpole_reruns.png"
fig.savefig(output, dpi=300)
plt.close(fig)

print("Saved:", output)
