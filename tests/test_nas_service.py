import sqlite3

import cv2
import numpy as np
import pytest

from lumipet_nas.health import HealthResult
from lumipet_nas.service import Service, acquire_lock
from tests.nas_fakes import FakeReID, example_settings

OK = lambda s: HealthResult(True, "ok")      # noqa: E731
DOWN = lambda s: HealthResult(False, "tcp")  # noqa: E731


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _video(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 32))
    for _ in range(3):
        w.write(np.zeros((32, 32, 3), np.uint8))
    w.release()


def _photo(root, rel, data=b"img"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


@pytest.fixture
def env(tmp_path):
    s = example_settings()
    s.nas.registry_dir = tmp_path / "nas/cat-reid/registry"
    s.nas.results_dir = tmp_path / "nas/cat-reid/results"
    s.nas.embeddings_dir = tmp_path / "nas/cat-reid/embeddings"
    s.nas.clips_dir = tmp_path / "nas/cam-clips"
    s.local.state_dir = tmp_path / "state"
    s.local.embeddings_dir = tmp_path / "emb"
    s.local.min_free_gb = 0
    s.lumipet.require_gpu = False
    for d in (s.nas.registry_dir, s.nas.results_dir, s.nas.clips_dir):
        d.mkdir(parents=True)

    reid = FakeReID(predict_frames=2)
    reid.cfg.db_path = str(tmp_path / "emb" / "ci_15.db")
    (tmp_path / "emb").mkdir()
    sqlite3.connect(reid.cfg.db_path).close()
    built = []

    def factory():
        built.append(1)
        return reid

    clock = Clock()
    svc = Service(s, factory, health_fn=OK, clock=clock)
    return s, svc, reid, clock, built


def _two_cycles(svc, clock, **kw):
    svc.run_cycle(**kw)
    clock.t += 11
    return svc.run_cycle(**kw)


def test_unhealthy_cycle_touches_nothing(env):
    s, svc, reid, clock, _ = env
    svc.health_fn = DOWN
    svc.startup()
    _photo(s.nas.registry_dir, "연이/1.jpg")
    _video(s.nas.clips_dir / "CAM_a/2026-11-01/185311_trigger.mp4")
    res = _two_cycles(svc, clock)
    assert res["health"] is False
    assert reid.calls == []
    assert svc.ledger.status_counts() == {}


def test_registry_change_reloads_and_pushes(env):
    s, svc, reid, clock, _ = env
    svc.startup()
    _photo(s.nas.registry_dir, "연이/1.jpg")
    res = svc.run_cycle()
    assert "register_files" not in reid.names()      # 아직 안정화 전
    clock.t += 11
    res = svc.run_cycle()
    assert res["sync"].registered == 1
    assert "reload" in reid.names()
    assert (s.nas.embeddings_dir / "ci_15.db").exists()


def test_registry_before_clip(env):
    s, svc, reid, clock, _ = env
    svc.startup()
    _photo(s.nas.registry_dir, "연이/1.jpg")
    _video(s.nas.clips_dir / "CAM_a/2026-11-01/185311_trigger.mp4")
    _two_cycles(svc, clock)
    names = [n for n in reid.names() if n in ("register_files", "predict")]
    assert names == ["register_files", "predict"]


def test_one_clip_per_cycle(env):
    s, svc, reid, clock, _ = env
    svc.startup()
    _video(s.nas.clips_dir / "CAM_a/2026-11-01/185311_trigger.mp4")
    _video(s.nas.clips_dir / "CAM_a/2026-11-01/192659_trigger.mp4")
    res = _two_cycles(svc, clock)
    assert reid.names().count("predict") == 1
    assert res["clip"] == "done" and res["pending"] == 1
    res = svc.run_cycle()
    assert reid.names().count("predict") == 2
    assert res["pending"] == 0


def test_excluded_camera_ignored(env):
    s, svc, reid, clock, _ = env
    svc.startup()
    _video(s.nas.clips_dir / "cam01/2026/08/02/cam01_20260802_195025.mp4")
    _two_cycles(svc, clock)
    assert "predict" not in reid.names()


def test_scan_error_aborts_registry_without_deletes(env):
    import shutil
    s, svc, reid, clock, _ = env
    svc.startup()
    _photo(s.nas.registry_dir, "연이/1.jpg")
    _two_cycles(svc, clock)
    shutil.rmtree(s.nas.registry_dir)
    clock.t += 11
    res = svc.run_cycle()
    assert "delete_image" not in reid.names()
    assert res["sync"] is None


def test_require_gpu_refuses(env, monkeypatch):
    import torch
    s, svc, _, _, built = env
    s.lumipet.require_gpu = True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU"):
        svc.startup()
    assert built == []


def test_startup_resets_inflight(env):
    s, svc, reid, clock, _ = env
    svc.startup()
    _video(s.nas.clips_dir / "CAM_a/2026-11-01/185311_trigger.mp4")
    svc.run_cycle()
    clock.t += 11
    reid.predict_error = KeyboardInterrupt()   # 처리 중 강제 종료 흉내
    with pytest.raises(KeyboardInterrupt):
        svc.run_cycle()
    assert svc.ledger.status_counts() == {"processing": 1}

    reid.predict_error = None
    svc2 = Service(s, lambda: reid, health_fn=OK, clock=clock)
    svc2.startup()
    assert svc2.ledger.status_counts() == {"pending": 1}
    assert svc2.run_cycle()["clip"] == "done"


def test_startup_restores_db_from_nas(env, tmp_path):
    s, svc, reid, _, _ = env
    import os
    os.remove(reid.cfg.db_path)
    s.nas.embeddings_dir.mkdir(parents=True)
    conn = sqlite3.connect(str(s.nas.embeddings_dir / "ci_15.db"))
    conn.execute("CREATE TABLE marker (x)")
    conn.commit()
    conn.close()
    svc.startup()
    tables = sqlite3.connect(reid.cfg.db_path).execute("SELECT name FROM sqlite_master").fetchall()
    assert ("marker",) in tables


def test_lock_prevents_second_instance(tmp_path):
    first = acquire_lock(tmp_path / "x.lock")
    with pytest.raises(RuntimeError, match="already running"):
        acquire_lock(tmp_path / "x.lock")
    first.close()
    acquire_lock(tmp_path / "x.lock").close()


def test_cli_status_runs_without_model(env, capsys, monkeypatch):
    from lumipet_nas import cli
    s, svc, _, _, built = env
    svc.ledger.close()
    monkeypatch.setattr(cli, "load_settings", lambda *a, **k: s)
    monkeypatch.setattr(cli, "make_reid_factory", lambda settings: pytest.fail("model factory used"))
    assert cli.main(["status"]) == 0
    assert "pending" in capsys.readouterr().out
    assert built == []


def test_startup_pushes_db_copy_once(env):
    """복사 대기 중에 종료되면 그 상태가 사라진다. 시작 후 첫 정상 사이클에서 한 번 복사한다."""
    s, svc, reid, _, _ = env
    svc.startup()
    assert not (s.nas.embeddings_dir / "ci_15.db").exists()
    svc.run_cycle()
    assert (s.nas.embeddings_dir / "ci_15.db").exists()


def test_folder_rename_is_move_not_delete(env):
    """이름을 바꾼 직후엔 새 경로가 안정화 전이다. 그 사이클에 옛 경로를 삭제로 처리하면 이동을 놓친다."""
    s, svc, reid, clock, _ = env
    svc.startup()
    _photo(s.nas.registry_dir, "연이/1.jpg", b"a")
    _two_cycles(svc, clock)
    (s.nas.registry_dir / "연이").rename(s.nas.registry_dir / "연이2")

    clock.t += 11
    svc.run_cycle()
    assert "delete_image" not in reid.names()
    clock.t += 11
    svc.run_cycle()
    assert "delete_image" not in reid.names()
    assert ("move_image", str(s.nas.registry_dir / "연이/1.jpg"), str(s.nas.registry_dir / "연이2/1.jpg"),
            "연이2") in reid.calls


def test_cli_reprocess_requeues_without_model(env, capsys, monkeypatch):
    from lumipet_nas import cli
    from lumipet_nas.scanner import FileEntry
    s, svc, _, _, built = env
    svc.ledger.enqueue_clips([FileEntry("CAM_a/d/1.mp4", "/x/1.mp4", 1, 1.0)])
    svc.ledger.mark_clip("CAM_a/d/1.mp4", "done")
    svc.ledger.close()
    monkeypatch.setattr(cli, "load_settings", lambda *a, **k: s)
    monkeypatch.setattr(cli, "make_reid_factory", lambda settings: pytest.fail("model factory used"))
    assert cli.main(["reprocess", "CAM_a/*"]) == 0
    assert "re-queued 1" in capsys.readouterr().out
    assert built == []


def test_cli_reprocess_requires_pattern_or_all(env, monkeypatch):
    from lumipet_nas import cli
    s, svc, _, _, _ = env
    svc.ledger.close()
    monkeypatch.setattr(cli, "load_settings", lambda *a, **k: s)
    with pytest.raises(SystemExit):
        cli.main(["reprocess"])
