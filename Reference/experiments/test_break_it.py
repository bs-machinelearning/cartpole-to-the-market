import json

import pytest

from Reference.evaluation.market_config import DEFAULT_CONFIG, load_market_config
from Reference.experiments.break_it import (
    CELLS,
    build_cell_config,
    cell_path,
    cell_switches,
    check_cell_config,
    load_cell_config,
)


@pytest.fixture
def honest():
    return load_market_config(DEFAULT_CONFIG, verify=False)


def test_eight_cells_cover_every_switch_combination():
    assert len(CELLS) == 8
    assert set(CELLS.values()) == {(r, c, p) for r in (False, True) for c in (False, True) for p in (False, True)}
    for name, (r, c, p) in CELLS.items():
        letters = ("R" if r else "") + ("C" if c else "") + ("P" if p else "")
        assert name == (letters or "honest")


@pytest.mark.parametrize("cell", list(CELLS))
def test_committed_file_matches_the_honest_config(cell, honest):
    config = load_cell_config(cell, verify=False)
    assert config == build_cell_config(honest, cell)


LAUNCHED = [c for c in CELLS if c != "honest"]


def test_the_honest_cell_is_never_launched():
    with pytest.raises(ValueError, match="reuses the honest runs"):
        cell_switches(load_cell_config("honest", verify=False))


@pytest.mark.parametrize("cell", LAUNCHED)
def test_switches(cell):
    r, c, p = CELLS[cell]
    switches = cell_switches(load_cell_config(cell, verify=False))
    assert switches == {"cell": cell, "random_split": r, "peek": p, "cost_bps": 0 if c else 2}


def test_only_the_switches_differ_from_honest(honest):
    config = build_cell_config(honest, "RCP")
    differing = {k for k in config if config.get(k) != honest.get(k)}
    assert differing == {"cost_bps", "break_it"}
    assert config["algorithms"] == honest["algorithms"]
    assert config["data"] == honest["data"]
    assert config["code_version"] == honest["code_version"]


def test_random_split_cells_carry_the_protocol_chunk_rules(honest):
    for cell, (r, _, _) in CELLS.items():
        rules = build_cell_config(honest, cell)["break_it"]["random_split_rules"]
        assert rules == ({"chunks": 12, "chunk_sessions": 63} if r else None)
        if r:
            assert rules["chunks"] * rules["chunk_sessions"] == 756  # same training length as honest


def test_only_the_honest_cell_reuses_runs(honest):
    assert [c for c in CELLS if build_cell_config(honest, c)["break_it"]["reuse_honest_runs"]] == ["honest"]


def test_a_tampered_cell_is_refused(honest):
    config = build_cell_config(honest, "P")
    config["algorithms"]["PPO"]["learning_rate"] = 0.001
    with pytest.raises(ValueError, match="algorithms"):
        check_cell_config(config, honest)


def test_a_cell_with_the_wrong_cost_is_refused(honest):
    config = build_cell_config(honest, "C")
    config["cost_bps"] = 2
    with pytest.raises(ValueError, match="cost_bps"):
        check_cell_config(config, honest)


def test_unknown_cell_is_refused():
    with pytest.raises(ValueError, match="unknown cell"):
        cell_path("RR")


def test_files_are_plain_json():
    for cell in CELLS:
        json.loads(cell_path(cell).read_text(encoding="utf-8"))
