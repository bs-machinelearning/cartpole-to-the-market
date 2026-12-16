"""The eight break-it cells (Step 4) as config files. Owner: Exp.

Each cell is the frozen honest config with up to three shortcuts switched on
(Reporting Protocol, Break-it experiment):

- R, random split: training on 12 random, non-overlapping 63-session chunks
  from anywhere outside the test block, each its own episode starting flat.
  Testing is unchanged.
- C, zero costs: cost_bps = 0 in training and in testing.
- P, one-bar peek: the observation also holds log_returns[j], the return the
  position is about to earn, in training and in testing.

Everything else (data, hashes, code_version, k, budget, reward scale and the
PPO and DQN settings) is copied unchanged from the honest config, and
``check_cell_config`` refuses a cell file that differs anywhere else. The
honest cell is listed for completeness: it reuses the honest runs and is
never launched again.

The launcher reads the switches with ``cell_switches(config)``:

    config = load_cell_config("RCP")       # the honest cell is refused here
    cell_switches(config)   # {"cell": "RCP", "random_split": True, "peek": True, "cost_bps": 0}

and writes ``"slice": "break_it"`` and ``"cell": config["break_it"]["cell"]``
into every row's other_metrics.

Regenerate the files after any change here with
``uv run python -m Reference.experiments.break_it``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from Reference.evaluation.market_config import DEFAULT_CONFIG, load_market_config

REPO_ROOT = Path(__file__).resolve().parents[2]
CELL_DIR = REPO_ROOT / "4. Break It" / "configs"

# Cell name -> (random split R, zero costs C, one-bar peek P). Order as in the protocol.
CELLS = {
    "honest": (False, False, False),
    "R": (True, False, False),
    "C": (False, True, False),
    "P": (False, False, True),
    "RC": (True, True, False),
    "RP": (True, False, True),
    "CP": (False, True, True),
    "RCP": (True, True, True),
}
# The chunk rules fixed in the protocol (Break-it > Random split).
RANDOM_SPLIT = {"chunks": 12, "chunk_sessions": 63}


def cell_path(cell: str) -> Path:
    if cell not in CELLS:
        raise ValueError(f"unknown cell {cell!r}; expected one of {', '.join(CELLS)}")
    return CELL_DIR / f"config_break_it_{cell}.json"


def build_cell_config(honest: dict, cell: str) -> dict:
    """The honest config with this cell's switches; nothing else changes."""
    if cell not in CELLS:
        raise ValueError(f"unknown cell {cell!r}; expected one of {', '.join(CELLS)}")
    random_split, zero_cost, peek = CELLS[cell]
    config = copy.deepcopy(honest)
    if zero_cost:
        config["cost_bps"] = 0
    config["break_it"] = {
        "cell": cell,
        "random_split": random_split,
        "zero_cost": zero_cost,
        "peek": peek,
        "random_split_rules": dict(RANDOM_SPLIT) if random_split else None,
        "reuse_honest_runs": cell == "honest",
    }
    return config


def check_cell_config(config: dict, honest: dict) -> None:
    """Refuse a cell config that differs from the honest one beyond its switches."""
    block = config.get("break_it")
    if not isinstance(block, dict) or block.get("cell") not in CELLS:
        raise ValueError("config has no valid 'break_it' block with a known cell")
    expected = build_cell_config(honest, block["cell"])
    if config != expected:
        changed = sorted(k for k in set(config) | set(expected) if config.get(k) != expected.get(k))
        raise ValueError(
            f"cell {block['cell']} differs from the honest config beyond its switches: {', '.join(changed)}"
        )


def load_cell_config(cell: str, *, verify: bool = True, honest_path=DEFAULT_CONFIG) -> dict:
    """Load one cell's config, check it against the honest config and, with verify, the data hashes."""
    path = cell_path(cell)
    config = load_market_config(path, verify=verify)
    honest = load_market_config(honest_path, verify=False)
    check_cell_config(config, honest)
    if config["break_it"]["cell"] != cell:
        raise ValueError(f"{path.name} holds cell {config['break_it']['cell']}, not {cell}")
    return config


def cell_switches(config: dict) -> dict:
    """What the harness and launcher need from a cell config.

    Refuses the honest cell: it reuses the honest runs, and a row carrying a
    cell can never be logged as honest (check_run_log), so launching it would
    only produce duplicates outside the search family.
    """
    block = config["break_it"]
    if block["reuse_honest_runs"]:
        raise ValueError("the honest cell reuses the honest runs and is not launched again")
    return {
        "cell": block["cell"],
        "random_split": block["random_split"],
        "peek": block["peek"],
        "cost_bps": config["cost_bps"],
    }


def write_cell_configs(honest_path=DEFAULT_CONFIG, out_dir=CELL_DIR) -> list[Path]:
    """Write all eight cell configs from the honest config."""
    honest = load_market_config(honest_path, verify=False)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for cell in CELLS:
        path = out_dir / f"config_break_it_{cell}.json"
        path.write_text(json.dumps(build_cell_config(honest, cell), indent=2) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


if __name__ == "__main__":
    for written in write_cell_configs():
        print(written.relative_to(REPO_ROOT))
