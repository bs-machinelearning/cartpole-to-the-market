"""Load the frozen market config and check that its data files are the frozen ones.

The protocol counts a trial as one combination of config (everything except
the seed), data file and ``code_version`` (Rule for counting trials). This
module makes the last two checkable:

- ``code_version`` is a whole number in the config. Raise it by one whenever a
  code change alters results; the run log then shows which runs belong
  together.
- ``data`` names each data file with its SHA-256 hash. ``load_market_config``
  refuses to go on if a file is missing or its contents have changed.

The launcher calls ``load_market_config`` once at start and writes
``run_fingerprint(config)`` into every run's ``other_metrics``:

    config = load_market_config()
    fingerprint = run_fingerprint(config)   # {"code_version": 1, "prices_sha256": ..., ...}
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "3. Honest Evaluation" / "config_market_training.json"
DATA_FILES = ("prices", "risk_free_quotes")


def file_sha256(path) -> str:
    """SHA-256 of a file's bytes, as 64 hex characters."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_market_config(path=DEFAULT_CONFIG, *, verify=True, repo_root=REPO_ROOT) -> dict:
    """Read the config; with ``verify``, check code_version and every data file's hash."""
    with open(path, encoding="utf-8") as f:
        config = json.load(f)

    version = config.get("code_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"{path}: code_version must be a whole number from 1 up, got {version!r}")

    data = config.get("data")
    if not isinstance(data, dict):
        raise ValueError(f"{path}: 'data' must list the data files and their SHA-256 hashes")
    for name in DATA_FILES:
        if name not in data or f"{name}_sha256" not in data:
            raise ValueError(f"{path}: 'data' needs '{name}' and '{name}_sha256'")

    if verify:
        for name in DATA_FILES:
            file = Path(repo_root) / data[name]
            if not file.exists():
                raise ValueError(f"data file '{data[name]}' does not exist on this computer")
            actual = file_sha256(file)
            if actual != data[f"{name}_sha256"]:
                raise ValueError(
                    f"data file '{data[name]}' has changed: SHA-256 is {actual}, the config "
                    f"expects {data[f'{name}_sha256']}. Do not run fits on changed data."
                )
    return config


def run_fingerprint(config: dict) -> dict:
    """What every run's log row records about its code and data (for other_metrics)."""
    out = {"code_version": config["code_version"]}
    for name in DATA_FILES:
        out[f"{name}_sha256"] = config["data"][f"{name}_sha256"]
    return out
