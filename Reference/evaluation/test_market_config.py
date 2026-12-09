import json
import shutil

import pytest

from Reference.evaluation import market_config as mc


def test_the_frozen_config_loads_and_its_data_files_match():
    config = mc.load_market_config()
    assert config["code_version"] >= 1
    fp = mc.run_fingerprint(config, machine=False)
    assert set(fp) == {"code_version", "prices_sha256", "risk_free_quotes_sha256"}
    assert all(len(fp[k]) == 64 for k in ("prices_sha256", "risk_free_quotes_sha256"))


def test_the_fingerprint_says_where_the_fit_ran():
    import platform
    from importlib import metadata

    fp = mc.run_fingerprint(mc.load_market_config())
    for key in ("platform", "processor", "python", *mc.LIBRARIES):
        assert key in fp
    assert fp["platform"] == platform.platform(terse=True)
    assert fp["numpy"] == metadata.version("numpy")
    # no hostname: the log's owner column already says whose machine it was
    assert platform.node() not in json.dumps(fp)
    # it must fit in the run log's other_metrics, which is JSON
    assert json.loads(json.dumps(fp)) == fp


def copy_setup(tmp_path):
    """A repo-like folder with the config and its data files, for tampering with."""
    config = json.loads(mc.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    for name in mc.DATA_FILES:
        target = tmp_path / config["data"][name]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(mc.REPO_ROOT / config["data"][name], target)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return config, path


def test_a_changed_data_file_is_refused(tmp_path):
    config, path = copy_setup(tmp_path)
    with open(tmp_path / config["data"]["prices"], "a", encoding="utf-8") as f:
        f.write("2026-01-02,1,1,1,1\n")
    with pytest.raises(ValueError, match="has changed"):
        mc.load_market_config(path, repo_root=tmp_path)


def test_a_missing_data_file_is_refused(tmp_path):
    config, path = copy_setup(tmp_path)
    (tmp_path / config["data"]["risk_free_quotes"]).unlink()
    with pytest.raises(ValueError, match="does not exist"):
        mc.load_market_config(path, repo_root=tmp_path)


@pytest.mark.parametrize("version", [None, 0, "1", 1.5, True])
def test_code_version_must_be_a_whole_number_from_1(tmp_path, version):
    config, path = copy_setup(tmp_path)
    if version is None:
        del config["code_version"]
    else:
        config["code_version"] = version
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="code_version"):
        mc.load_market_config(path, repo_root=tmp_path)


def test_data_hashes_are_required(tmp_path):
    config, path = copy_setup(tmp_path)
    del config["data"]["prices_sha256"]
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="prices_sha256"):
        mc.load_market_config(path, repo_root=tmp_path)
