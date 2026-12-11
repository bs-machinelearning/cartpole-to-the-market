import numpy as np
import pandas as pd
import pytest

from Reference.evaluation import honest_results as hr
from Reference.evaluation import metrics

ETFS = hr.ETFS
SEEDS = (0, 1, 2)


def daily_table(path, rng, days, *, rf=None):
    rf = np.full(len(days), 1e-4) if rf is None else rf
    t = pd.DataFrame({"date": days.strftime("%Y-%m-%d")})
    for etf in ETFS:
        pos = (rng.random(len(days)) > 0.4).astype(float)
        t[f"{etf}_position"] = pos
        t[f"{etf}_return"] = pos * rng.normal(3e-4, 0.01, len(days)) + (1 - pos) * rf
        t[f"{etf}_cost"] = 0.0
    t["portfolio_return"] = t[[f"{e}_return" for e in ETFS]].mean(axis=1)
    t["risk_free"] = rf
    t.to_csv(path, index=False)
    return t


def row(run_id, algorithm, seed, path, *, status="completed", env="TradingEnv-v0", **other):
    o = {"code_version": 1, "slice": "honest", "cost_bps": 2, "budget": 100000, "reward_scale": 100, "k": 20,
         "prices_sha256": "abc"}
    o.update(other)
    return {"run_id": run_id, "environment": env, "algorithm": algorithm, "seed": str(seed),
            "status": status, "config": "cfg.json", "returns_path": str(path), "_other": o}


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
        for seed in SEEDS:
            p = tmp_path / f"{alg}{seed}.csv"
            daily_table(p, rng, days)
            rows.append(row(f"{alg}{seed}", alg, seed, p))

    def new_run(name, alg, seed, n_days=None, **kw):
        p = tmp_path / f"{name}.csv"
        daily_table(p, rng, days if n_days is None else days[:n_days])
        return row(name, alg, seed, p, **kw)

    return tmp_path, rows, new_run


def evaluate(rows, tmp, **kw):
    return hr.evaluate(rows, root=tmp, seeds=SEEDS, **kw)


def test_the_search_family_is_the_honest_slice(world):
    tmp, rows, _ = world
    rows += [row("dev", "PPO", 0, "x", env="TradingEnv-v0-dev", slice="development"),
             row("half", "PPO", 0, "x", half=True),
             row("cell", "PPO", 0, "x", slice="break_it"),
             {**row("noslice", "PPO", 0, "x"), "_other": {"code_version": 1, "cost_bps": 2}}]
    family = hr.search_family(rows)
    assert sorted(k[1] for k in family) == ["DQN", "PPO"]
    assert all(len(v) == 3 for v in family.values())


def test_other_data_or_cost_is_a_new_trial_benchmarked_on_its_own_data(world):
    tmp, rows, new_run = world
    rows += [new_run(f"new{s}", "PPO", s, prices_sha256="new") for s in SEEDS]
    res = evaluate(rows, tmp)
    assert res["M"] == 3
    new = next(k for k in res["configs"] if "prices_sha256=new" in k)
    assert res["configs"][new]["status"] == "no_benchmark"  # no buy and hold on the new data yet
    rows.append(new_run("bhnew", "buy_hold", 0, prices_sha256="new"))
    res = evaluate(rows, tmp)
    assert res["configs"][new]["status"] == "complete" and res["buy_hold_runs"][new] == "bhnew"


def test_the_benchmark_matches_cost_and_data_and_a_choice_is_noted(world):
    tmp, rows, new_run = world
    rows.append(new_run("zbh5", "buy_hold", 0, cost_bps=5))  # later, but another cost level
    assert hr.baseline_row(rows, "buy_hold")["run_id"] == "bh"
    rows.append(new_run("zbh2", "buy_hold", 0))
    notes = []
    assert hr.baseline_row(rows, "buy_hold", notes=notes)["run_id"] == "zbh2" and len(notes) == 1


def test_pooling_matches_the_protocol_built_by_hand(world):
    tmp, rows, _ = world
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
    tmp, rows, new_run = world
    rows.append(new_run("bug", "PPO", 0, status="buggy", code_version=2))
    res = evaluate(rows, tmp)
    assert res["M"] == 3
    assert res["left_out_of_spread_and_rho"]["PPO (code_version 2)"]["status"] == "buggy"
    assert sorted(res["main_claim"]["rho_configs"]) == ["DQN (code_version 1)", "PPO (code_version 1)"]


def test_an_abandoned_configuration_scored_on_every_day_stays_in_the_spread(world):
    tmp, rows, new_run = world
    rows += [new_run(f"ab{s}", "A2C", s, status="abandoned") for s in SEEDS]
    res = evaluate(rows, tmp)
    assert res["M"] == 3 and res["configs"]["A2C (code_version 1)"]["status"] == "complete"
    assert "A2C (code_version 1)" in res["main_claim"]["rho_configs"]


def test_a_crash_rerun_with_the_same_seed_is_not_a_new_trial(world):
    tmp, rows, new_run = world
    rows.append(new_run("crash", "PPO", 1, status="crashed", n_days=50))
    res = evaluate(rows, tmp)
    assert res["M"] == 2 and not res["left_out_of_spread_and_rho"]
    assert any("not a new trial" in n for n in res["configs"]["PPO (code_version 1)"]["notes"])


def test_a_configuration_missing_a_seed_or_covering_part_of_the_period_is_partial(world):
    tmp, rows, new_run = world
    rows.append(new_run("short", "A2C", 0, n_days=200))
    rows += [new_run(f"A2C{s}", "A2C", s) for s in (1, 2)]
    res = evaluate(rows, tmp)
    assert res["M"] == 3
    info = res["left_out_of_spread_and_rho"]["A2C (code_version 1)"]
    assert info["status"] == "partial" and any("partial" in n for n in info["notes"])


def test_two_complete_rows_for_one_seed_is_an_error(world):
    tmp, rows, new_run = world
    rows.append(new_run("dup", "PPO", 0))
    with pytest.raises(ValueError, match="two completed rows"):
        evaluate(rows, tmp)


def test_changes_without_runs_add_to_m(world):
    tmp, rows, _ = world
    base, more = evaluate(rows, tmp), evaluate(rows, tmp, extra_trials=1)
    assert (base["M"], more["M"]) == (2, 3)
    assert more["main_claim"]["DSR_at_M"] <= base["main_claim"]["DSR_at_M"]


def test_the_headline_is_chosen_on_alpha_and_used_for_the_secondary_too(world):
    tmp, rows, _ = world
    res = evaluate(rows, tmp)
    best = max((k for k in res["configs"]), key=lambda k: res["configs"][k]["alpha_sharpe_daily"])
    assert res["headline"] == best == res["main_claim"]["headline"] == res["secondary"]["headline"]
    assert res["main_claim"]["DSR_at_N_hat"] >= res["main_claim"]["DSR_at_M"]  # N-hat <= M
    assert set(res["hypothetical_N"]) == {10, 50, 100}


def test_the_dsr_script_renders_every_section(world):
    import importlib.util
    from Reference.evaluation.check_run_log import REPO_ROOT

    spec = importlib.util.spec_from_file_location("run_honest_dsr", REPO_ROOT / "5. Deflation" / "run_honest_dsr.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    tmp, rows, _ = world
    text = script.render(evaluate(rows, tmp))
    for heading in ("Pooled scores", "Main claim", "Secondary", "Hypothetical numbers of trials", "Conventions"):
        assert heading in text
    assert "(decides, cut-off 0.95" in text and "descriptive)" in text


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
