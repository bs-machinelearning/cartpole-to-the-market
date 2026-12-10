import csv
import importlib.util
import json
import sys

from Reference.evaluation.check_run_log import COLUMNS, REPO_ROOT

SCRIPT = REPO_ROOT / "3. Honest Evaluation" / "run_honest_baselines.py"


def load(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_honest_baselines_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    log = tmp_path / "run_log.csv"
    with open(log, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=COLUMNS).writeheader()
    monkeypatch.setattr(module, "RUN_LOG", log)
    monkeypatch.setattr(module, "RETURNS_DIR", tmp_path / "returns")
    monkeypatch.setattr(sys, "argv", ["x", "--owner", "Test"])
    return module, log


def test_both_baselines_are_logged_on_every_honest_test_day_and_only_once(tmp_path, monkeypatch, capsys):
    module, log = load(tmp_path, monkeypatch)
    module.main()
    module.main()  # a second run must skip both
    assert capsys.readouterr().out.count("already in the run log") == 2

    with open(log, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["algorithm"] for r in rows] == ["buy_hold", "flat"]
    for r in rows:
        other = json.loads(r["other_metrics"])
        assert r["environment"] == "TradingEnv-v0" and r["status"] == "completed"
        assert other["slice"] == "honest" and other["code_version"] >= 1
        assert (other["n_days"], other["windows"]) == (4152, 33)
        assert (other["first_test_day"], other["last_test_day"]) == ("2009-07-01", "2025-12-31")
        assert (tmp_path / "returns" / f"{r['run_id']}.csv").exists()
    flat = json.loads(rows[1]["other_metrics"])
    assert flat["exposure"] == 0
