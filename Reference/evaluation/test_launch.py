import csv
import importlib.util
import json
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from Reference.experiments.break_it import load_cell_config
from Reference.evaluation import launch
from Reference.evaluation.check_run_log import COLUMNS, REPO_ROOT, check_row
from Reference.evaluation.honest_results import search_family

LAUNCHER = REPO_ROOT / "3. Honest Evaluation" / "run_market_training.py"


def write_log(path, rows=()):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in COLUMNS})


def row(seed, algorithm, status="completed", environment="TradingEnv-v0", code_version=1):
    other = {} if code_version is None else {"code_version": code_version}
    return {"run_id": f"r{seed}{algorithm}{status}", "seed": str(seed), "algorithm": algorithm,
            "status": status, "environment": environment, "other_metrics": json.dumps(other)}


# ---------------------------------------------------------------- logged_fits
def test_logged_fits_counts_only_completed_rows_of_this_environment_and_code_version(tmp_path):
    log = tmp_path / "run_log.csv"
    write_log(log, [
        row(0, "PPO"),
        row(1, "PPO", status="buggy"),                    # must be rerun
        row(2, "PPO", status="crashed"),
        row(3, "PPO", environment="TradingEnv-v0-dev"),   # rehearsal, not the honest grid
        row(4, "PPO", code_version=2),                    # a different trial
        row(5, "PPO", code_version=None),                 # logged before code_version existed
        row(0, "DQN"),
    ])
    assert launch.logged_fits("TradingEnv-v0", 1, log) == {(0, "PPO"), (0, "DQN")}
    assert launch.logged_fits("TradingEnv-v0-dev", 1, log) == {(3, "PPO")}


def test_logged_fits_with_no_log_is_empty(tmp_path):
    assert launch.logged_fits("TradingEnv-v0", 1, tmp_path / "missing.csv") == set()


# ---------------------------------------------------------------- collect
def test_collect_keeps_going_after_a_failure():
    def work(x):
        if x == 2:
            raise RuntimeError("boom")
        return x * 10

    got, seen = {}, []
    with ThreadPoolExecutor(2) as pool:
        futures = {pool.submit(work, x): x for x in range(5)}
        failures = launch.collect(futures, got.__setitem__, lambda label, e: seen.append(label))
    assert got == {0: 0, 1: 10, 3: 30, 4: 40}
    assert [label for label, _ in failures] == [2] and seen == [2]
    assert str(failures[0][1]) == "boom"


def test_collect_counts_an_error_while_logging_as_a_failure():
    def on_result(label, value):
        if label == "b":
            raise ValueError("could not log")

    with ThreadPoolExecutor(1) as pool:
        futures = {pool.submit(lambda: 1): "a", pool.submit(lambda: 2): "b"}
        failures = launch.collect(futures, on_result)
    assert [label for label, _ in failures] == ["b"]


# ---------------------------------------------------------------- the launcher end to end
@pytest.fixture
def launcher(tmp_path, monkeypatch):
    """The real launcher on the development slice, with fits faked and threads for processes."""
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(set_num_threads=lambda n: None))
    spec = importlib.util.spec_from_file_location("run_market_training_under_test", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    log = tmp_path / "run_log.csv"
    write_log(log)
    monkeypatch.setattr(module, "RUN_LOG", log)
    monkeypatch.setattr(module, "RETURNS_DIR", tmp_path / "returns")
    monkeypatch.setattr(module, "ProcessPoolExecutor",
                        lambda max_workers, mp_context, initializer, initargs: ThreadPoolExecutor(max_workers))

    failing = set()
    fits = {}

    def fake_fit(etf, windows, fit_config, returns, run_name):
        fits[etf] = fit_config
        if (fit_config["seed"], etf) in failing:
            raise RuntimeError(f"fit blew up on {etf}")
        days = pd.DatetimeIndex([d for w in windows for d in w["test_days"]])
        return pd.DataFrame({"date": days, "position": 1.0,
                             "return": returns.reindex(days).to_numpy(), "cost": 0.0})

    monkeypatch.setattr(module, "run_sleeve", fake_fit)

    def run(*seeds, mode=("--development",)):
        monkeypatch.setattr(sys, "argv", ["x", "--owner", "Test", *mode, "--algorithm", "PPO",
                                          "--parallel-fits", "2", "--seeds", *map(str, seeds)])
        module.main()

    def logged():
        with open(log, newline="", encoding="utf-8") as f:
            return [(int(r["seed"]), r["algorithm"]) for r in csv.DictReader(f)]

    return types.SimpleNamespace(run=run, logged=logged, failing=failing, log=log, fits=fits)


def test_a_failed_fit_does_not_stop_the_others_and_a_rerun_only_does_what_is_missing(launcher, capsys):
    launcher.failing.add((1, "TLT"))
    with pytest.raises(SystemExit) as stop:
        launcher.run(0, 1, 2)
    assert stop.value.code == 1
    assert sorted(launcher.logged()) == [(0, "PPO"), (2, "PPO")]
    assert "PPO seed 1" in capsys.readouterr().out

    launcher.failing.clear()
    launcher.run(0, 1, 2)
    out = capsys.readouterr().out
    assert "Skipping dev PPO seed 0" in out and "Skipping dev PPO seed 2" in out
    assert sorted(launcher.logged()) == [(0, "PPO"), (1, "PPO"), (2, "PPO")]   # no duplicates

    launcher.run(0, 1, 2)
    assert "Nothing to run" in capsys.readouterr().out
    assert len(launcher.logged()) == 3


def test_break_it_cell_is_logged_and_excluded_from_honest_dsr(launcher):
    launcher.run(0, mode=())
    launcher.run(0, mode=("--cell", "C"))
    launcher.run(0, mode=("--cell", "C"))

    with launcher.log.open(newline="", encoding="utf-8") as f:
        honest, broken = csv.DictReader(f)
    honest["_other"] = json.loads(honest["other_metrics"])
    broken["_other"] = json.loads(broken["other_metrics"])

    assert check_row(broken)[0] == []
    assert broken["_other"]["slice"] == "break_it"
    assert broken["_other"]["cell"] == "C"
    assert broken["_other"]["cost_bps"] == 0
    assert broken["config"] == "4. Break It/configs/config_break_it_C.json"
    assert list(search_family([honest, broken]).values()) == [[honest]]


@pytest.mark.parametrize("cell", ["P", "R", "RCP"])
def test_cell_settings_reach_every_fit(launcher, cell):
    expected = load_cell_config(cell)["break_it"]
    launcher.run(0, mode=("--cell", cell))

    assert set(launcher.fits) == {"SPY", "TLT", "GLD", "DBC"}
    for fit_config in launcher.fits.values():
        assert fit_config["break_it"] == expected
