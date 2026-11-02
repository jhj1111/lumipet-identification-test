from pathlib import Path

import pytest
from pydantic import ValidationError

from lumipet_nas.settings import load_settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    import os
    for key in list(os.environ):
        if key.startswith("LUMIPET_NAS_"):
            monkeypatch.delenv(key)


def test_defaults_loaded():
    s = load_settings(env_file=None)
    assert s.clips.include == ["P4_*/**"]
    assert s.clips.exclude == ["cam01/**"]
    assert s.registry.sync_policy == "cascade"
    assert s.scan.interval_s == 15
    assert s.nas.results_dir == Path("/mnt/nas/cat-reid/results")
    assert s.lumipet.overrides == {"show": False, "save": False}


def test_env_overrides_nested(monkeypatch):
    monkeypatch.setenv("LUMIPET_NAS_REGISTRY__SYNC_POLICY", "no_action")
    monkeypatch.setenv("LUMIPET_NAS_SCAN__INTERVAL_S", "30")
    s = load_settings(env_file=None)
    assert s.registry.sync_policy == "no_action"
    assert s.scan.interval_s == 30


def test_dotenv_file_overrides(tmp_path):
    env = tmp_path / ".env"
    env.write_text("LUMIPET_NAS_REGISTRY__MAX_DELETE_RATIO=0.5\n")
    assert load_settings(env_file=str(env)).registry.max_delete_ratio == 0.5


def test_config_path_env(tmp_path, monkeypatch):
    alt = tmp_path / "alt.yaml"
    alt.write_text("clips:\n  include: ['cam01/**']\n  exclude: []\n")
    monkeypatch.setenv("LUMIPET_NAS_CONFIG", str(alt))
    s = load_settings(env_file=None)
    assert s.clips.include == ["cam01/**"]
    assert s.clips.exclude == []


def test_invalid_policy_rejected(monkeypatch):
    monkeypatch.setenv("LUMIPET_NAS_REGISTRY__SYNC_POLICY", "delete")
    with pytest.raises(ValidationError):
        load_settings(env_file=None)


def test_db_paths_follow_weights():
    s = load_settings(env_file=None)
    assert s.local_db_path("weights/ci_15.pth") == Path("embeddings/ci_15.db")
    assert s.nas_db_path("weights/ci_15.pth") == Path("/mnt/nas/cat-reid/embeddings/ci_15.db")
