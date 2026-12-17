"""Helpers for run_market_training.py: skip fits already logged, and keep going past a failed fit.

Kept apart from the launcher so they can be tested without PyTorch or Stable-Baselines3.
"""

import csv
import json
import traceback
from concurrent.futures import as_completed
from pathlib import Path

from Reference.evaluation.check_run_log import DEFAULT_LOG


def logged_fits(environment, code_version, log_path=DEFAULT_LOG, *, cell=None):
    """Completed (seed, algorithm) pairs for this environment, code version and cell.

    Only "completed" rows count. A row later marked "buggy" or "crashed" is not a finished
    fit, so the launcher runs it again. Rows from an older code_version (or with none) are
    different trials and are ignored.
    """
    path = Path(log_path)
    if not path.exists():
        return set()
    done = set()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status") != "completed" or row.get("environment") != environment:
                continue
            try:
                other = json.loads(row.get("other_metrics") or "{}")
                seed = int(row["seed"])
            except (ValueError, TypeError):
                continue
            if not isinstance(other, dict) or other.get("code_version") != code_version:
                continue
            if other.get("cell") != cell or (other.get("slice") == "break_it") != (cell is not None):
                continue
            done.add((seed, row["algorithm"]))
    return done


def collect(futures, on_result, on_failure=None):
    """Wait for every future; a failure in one does not stop the others.

    ``futures`` maps each future to a label. ``on_result(label, value)`` is called for each
    success; if it raises, that also counts as a failure of that label. Returns the list of
    (label, error) failures, in the order they happened.
    """
    failures = []
    for future in as_completed(futures):
        label = futures[future]
        try:
            on_result(label, future.result())
        except Exception as error:  # noqa: BLE001 - report it and carry on with the rest
            failures.append((label, error))
            if on_failure is not None:
                on_failure(label, error)
    return failures


def print_failure(label, error):
    print(f"FAILED {label}:", flush=True)
    traceback.print_exception(error)
