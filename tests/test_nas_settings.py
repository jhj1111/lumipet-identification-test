from pathlib import Path

import pytest
from pydantic import ValidationError

from lumipet_nas.settings import load_settings
from tests.nas_fakes import EXAMPLE_ENV


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    import os
    for key in list(os.environ):
        if key.startswith("LUMIPET_NAS_"):
            monkeypatch.delenv(key)


def test_example_env_loads():
    s = load_settings(env_file=EXAMPLE_ENV)
    assert s.nas.host == "192.168.0.10"
    assert s.nas.mount_points == [Path("/mnt/nas/cat-reid"), Path("/mnt/nas/cam-clips")]
    assert s.nas.results_dir == Path("/mnt/nas/cat-reid/results")
    assert s.clips.include == ["CAM_*/**"]
    assert s.clips.exclude == []
    # 환경과 무관한 값은 패키지 기본 YAML 에서 온다
    assert s.nas.port == 445
    assert s.registry.sync_policy == "cascade"
    assert s.scan.interval_s == 15
    assert s.lumipet.overrides == {"show": False, "save": False}


def test_committed_yaml_has_no_environment_values():
    """NAS 주소 · 경로 · 카메라 패턴은 공개 저장소의 기본 YAML 에 두지 않는다."""
    import yaml
    from lumipet_nas.settings import DEFAULT_YAML
    data = yaml.safe_load(DEFAULT_YAML.read_text())
    for key in ("host", "mount_points", "registry_dir", "clips_dir", "results_dir", "embeddings_dir"):
        assert key not in (data.get("nas") or {}), key
    assert "include" not in data["clips"]


def test_missing_environment_values_explained():
    with pytest.raises(ValueError) as exc:
        load_settings(env_file=None)
    msg = str(exc.value)
    assert "LUMIPET_NAS_NAS__HOST" in msg
    assert "LUMIPET_NAS_CLIPS__INCLUDE" in msg
    assert ".env.example" in msg


def test_env_overrides_nested(monkeypatch):
    monkeypatch.setenv("LUMIPET_NAS_REGISTRY__SYNC_POLICY", "no_action")
    monkeypatch.setenv("LUMIPET_NAS_SCAN__INTERVAL_S", "30")
    s = load_settings(env_file=EXAMPLE_ENV)
    assert s.registry.sync_policy == "no_action"
    assert s.scan.interval_s == 30


def test_dotenv_file_overrides(tmp_path):
    env = tmp_path / ".env"
    env.write_text(open(EXAMPLE_ENV).read() + "\nLUMIPET_NAS_REGISTRY__MAX_DELETE_RATIO=0.5\n")
    assert load_settings(env_file=str(env)).registry.max_delete_ratio == 0.5


def test_config_path_env(tmp_path, monkeypatch):
    alt = tmp_path / "alt.yaml"
    alt.write_text("clips:\n  exclude: ['cam01/**']\n")
    monkeypatch.setenv("LUMIPET_NAS_CONFIG", str(alt))
    s = load_settings(env_file=EXAMPLE_ENV)
    assert s.clips.exclude == ["cam01/**"]
    assert s.clips.include == ["CAM_*/**"]


def test_invalid_policy_rejected(monkeypatch):
    monkeypatch.setenv("LUMIPET_NAS_REGISTRY__SYNC_POLICY", "delete")
    with pytest.raises(ValidationError):
        load_settings(env_file=EXAMPLE_ENV)


def test_db_paths_follow_weights():
    s = load_settings(env_file=EXAMPLE_ENV)
    assert s.local_db_path("weights/ci_15.pth") == Path("embeddings/ci_15.db")
    assert s.nas_db_path("weights/ci_15.pth") == Path("/mnt/nas/cat-reid/embeddings/ci_15.db")
