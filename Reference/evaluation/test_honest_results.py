
import numpy as np
import pandas as pd
import pytest

from Reference.evaluation import honest_results as hr
from Reference.evaluation import metrics

ETFS = hr.ETFS


def daily_table(path, rng, days, *, flat=False, rf=None):
    rf = np.full(len(days), 1e-4) if rf is None else rf
    t = pd.DataFrame({"date": days.strftime("%Y-%m-%d")})
    for etf in ETFS:
        pos = np.zeros(len(days)) if flat else (rng.random(len(days)) > 0.4).astype(float)
        t[f"{etf}_position"] = pos
        t[f"{etf}_return"] = pos * rng.normal(3e-4, 0.01, len(days)) + (1 - pos) * rf
        t[f"{etf}_cost"] = 0.0
    t["portfolio_return"] = t[[f"{e}_return" for e in ETFS]].mean(axis=1)
    t["risk_free"] = rf
    t.to_csv(path, index=False)
    return t


def row(run_id, algorithm, seed, path, *, status="completed", env="TradingEnv-v0", **other):
    return {"run_id": run_id, "environment": env, "algorithm": algorithm, "seed": str(seed),
            "status": status, "config": "cfg.json", "returns_path": str(path),
            "_other": {"code_version": 1, "slice": "honest", **other}}


@pytest.fixture
def world(tmp_path):
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2010-01-01", periods=400)
    bh_path = tmp_path / "bh.csv"
    bh = daily_table(bh_path, rng, days)
    for etf in ETFS:  # buy and hold is always long
        bh[f"{etf}_position"] = 1.0
    bh.to_csv(bh_path, index=False)
    rows = [row("bh", "buy_hold", 0, bh_path)]
    for alg in ("PPO", "DQN"):
        for seed in range(3):
            p = tmp_path / f"{alg}{seed}.csv"
            daily_table(p, rng, days)
            rows.append(row(f"{alg}{seed}", alg, seed, p))
    return tmp_path, rows, rng, days


def test_the_search_family_leaves_out_baselines_development_and_the_side_check(world):
    tmp, rows, rng, days = world
    rows += [row("dev", "PPO", 0, "x", env="TradingEnv-v0-dev", slice="development"),
             row("half", "PPO", 0, "x", half=True),
             row("cell", "PPO", 0, "x", slice="break_it"),
             {**row("noslice", "PPO", 0, "x"), "_other": {"code_version": 1}}]
    family = hr.search_family(rows)
    assert sorted(k[1] for k in family) == ["DQN", "PPO"]
    assert all(len(v) == 3 for v in family.values())


def test_pooling_matches_the_protocol_built_by_hand(world):
    tmp, rows, _, _ = world
    family = hr.search_family(rows)
    ppo = next(v for k, v in family.items() if k[1] == "PPO")
    bh = hr.baseline_row(rows, "buy_hold")
    result, excess, alpha = hr.pooled(ppo, bh, root=tmp)

    tables = [pd.read_csv(r["returns_path"]) for r in ppo]
    bh_t = pd.read_csv(bh["returns_path"])
    sleeves = [t[f"{e}_return"].to_numpy() for t in tables for e in ETFS]
    benches = [bh_t[f"{e}_return"].to_numpy() for _ in tables for e in ETFS]
    rf = tables[0]["risk_free"].to_numpy()
    port = np.mean(sleeves, axis=0)
    assert result["sharpe_daily"] == pytest.approx(metrics.sharpe_ratio(port, rf))
    assert result["alpha_sharpe_daily"] == pytest.approx(metrics.portfolio_alpha_sharpe(sleeves, benches, rf))
    assert np.allclose(excess.to_numpy(), port - rf)
    assert result["n_sleeves"] == 12 and result["seeds"] == [0, 1, 2]


def test_a_buggy_configuration_counts_in_m_but_not_in_the_spread(world):
    tmp, rows, rng, days = world
    p = tmp / "bug.csv"
    daily_table(p, rng, days)
    rows.append({**row("bug", "PPO", 0, p, status="buggy"), "_other": {"code_version": 2, "slice": "honest"}})
    res = hr.evaluate(rows, root=tmp)
    assert res["M"] == 3
    assert list(res["left_out_of_spread_and_rho"]) == ["PPO (code_version 2)"]
    assert res["main_claim"]["M"] == 3
    assert sorted(res["main_claim"]["rho_configs"]) == ["DQN (code_version 1)", "PPO (code_version 1)"]


def test_the_headline_is_the_configuration_with_the_highest_alpha_sharpe(world):
    tmp, rows, _, _ = world
    res = hr.evaluate(rows, root=tmp)
    best = max(res["configs"], key=lambda k: res["configs"][k]["alpha_sharpe_daily"])
    assert res["headline"] == best == res["main_claim"]["headline"]
    assert res["main_claim"]["DSR_at_N_hat"] >= res["main_claim"]["DSR_at_M"]  # N-hat <= M
    assert set(res["hypothetical_N"]) == {10, 50, 100}


# ---------------------------------------------------------------- the real honest runs
def test_pooling_one_logged_seed_reproduces_its_run_log_row():
    rows = hr.read_log()
    family = hr.search_family(rows)
    if not family:
        pytest.skip("no honest runs logged yet")
    bh = hr.baseline_row(rows, "buy_hold")
    r = next(iter(family.values()))[0]
    result, _, _ = hr.pooled([r], bh)
    assert result["sharpe_daily"] == pytest.approx(float(r["test_sharpe_per_period"]), abs=1e-8)
    assert result["alpha_sharpe_daily"] == pytest.approx(r["_other"]["alpha_sharpe_daily"], abs=1e-6)


def test_the_dsr_script_renders_every_section(world):
    import importlib.util
    from Reference.evaluation.check_run_log import REPO_ROOT

    spec = importlib.util.spec_from_file_location("run_honest_dsr", REPO_ROOT / "5. Deflation" / "run_honest_dsr.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    tmp, rows, _, _ = world
    text = script.render(hr.evaluate(rows, root=tmp))
    for heading in ("Pooled scores", "Main claim", "Secondary", "Hypothetical numbers of trials"):
        assert heading in text
    assert "(decides, cut-off 0.95" in text and "descriptive)" in text
