import json
import os
from collections import namedtuple

import cv2
import numpy as np
import pytest

from lumipet_nas.clip_processor import ClipProcessor
from lumipet_nas.ledger import Ledger
from lumipet_nas.scanner import FileEntry
from tests.nas_fakes import FakeReID, example_settings

KEY = "CAM_a/2026-11-01/185311_trigger.mp4"
STEM = "20261101_185311"
SUFFIXES = [".mp4", ".csv", "_frames.csv", "_timeline.txt", "_meta.json"]


def _video(path, frames=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 32))
    for _ in range(frames):
        w.write(np.zeros((32, 32, 3), np.uint8))
    w.release()


@pytest.fixture
def env(tmp_path):
    s = example_settings()
    s.nas.clips_dir = tmp_path / "clips"
    s.nas.results_dir = tmp_path / "results"
    s.local.state_dir = tmp_path / "state"
    s.local.min_free_gb = 0
    lg = Ledger(tmp_path / "state" / "ledger.db", max_attempts=3)
    src = s.nas.clips_dir / KEY
    _video(src)
    lg.enqueue_clips([FileEntry(KEY, str(src), src.stat().st_size, src.stat().st_mtime)])
    return s, lg, src


def _run(s, lg, reid):
    proc = ClipProcessor(reid, s, lg)
    return proc, proc.process(lg.next_clip())


def _outputs(s, stem=STEM):
    d = s.nas.results_dir / "CAM_a" / "2026-11-01"
    return [d / f"{stem}{sfx}" for sfx in SUFFIXES]


def test_process_writes_four_files_to_results(env):
    s, lg, _ = env
    reid = FakeReID(predict_frames=10)
    _, status = _run(s, lg, reid)
    assert status == "done"
    assert all(p.exists() for p in _outputs(s))
    meta = json.loads(_outputs(s)[-1].read_text())
    assert meta["time_source"] == "pattern"
    assert meta["fps"] == pytest.approx(10.0)
    assert meta["n_frames"] == 10
    assert meta["processed_frames"] == 10
    assert meta["source_rel"] == KEY
    assert meta["extractor_weights"] == "weights/ci_15.pth"
    assert _outputs(s)[3].read_text(encoding="utf-8").startswith(f"# {STEM} · 185311_trigger.mp4")
    assert lg.get_clip(KEY).status == "done"
    assert not any((s.local.state_dir / "outbox").rglob("*.*"))


def test_missing_source_marks_gone(env):
    s, lg, src = env
    src.unlink()
    _, status = _run(s, lg, FakeReID())
    assert status == "gone"
    assert lg.get_clip(KEY).status == "gone"


def test_unreadable_video_retries(env):
    s, lg, src = env
    src.write_bytes(b"")
    _, status = _run(s, lg, FakeReID())
    assert status == "pending"
    assert lg.get_clip(KEY).attempts == 1


def test_predict_exception_retries(env):
    s, lg, _ = env
    _, status = _run(s, lg, FakeReID(predict_error=RuntimeError("boom")))
    assert status == "pending"
    row = lg.get_clip(KEY)
    assert row.attempts == 1 and "boom" in row.last_error


def test_cuda_oom_retries_and_empties_cache(env, monkeypatch):
    import torch
    s, lg, _ = env
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    _, status = _run(s, lg, FakeReID(predict_error=torch.cuda.OutOfMemoryError("oom")))
    assert status == "pending"
    assert emptied == [1]


def test_nas_write_failure_keeps_outbox(env, monkeypatch):
    import shutil
    s, lg, _ = env
    real_copy = shutil.copy2
    monkeypatch.setattr("lumipet_nas.clip_processor.shutil.copy2",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("NAS read-only")))
    proc, status = _run(s, lg, FakeReID(predict_frames=3))
    assert status == "outbox"
    assert lg.get_clip(KEY).status == "outbox"
    assert len(list((s.local.state_dir / "outbox").rglob(f"{STEM}*"))) == 5

    monkeypatch.setattr("lumipet_nas.clip_processor.shutil.copy2", real_copy)
    assert proc.flush_outbox() == 1
    assert lg.get_clip(KEY).status == "done"
    assert all(p.exists() for p in _outputs(s))


def test_low_disk_skips(env, monkeypatch):
    s, lg, _ = env
    s.local.min_free_gb = 5
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr("lumipet_nas.clip_processor.shutil.disk_usage", lambda p: Usage(10, 9, 1))
    reid = FakeReID()
    _, status = _run(s, lg, reid)
    assert status == "skipped"
    assert lg.get_clip(KEY).status == "pending"
    assert lg.get_clip(KEY).attempts == 0
    assert "predict" not in reid.names()


def test_collision_with_existing_result(env):
    s, lg, _ = env
    d = s.nas.results_dir / "CAM_a" / "2026-11-01"
    d.mkdir(parents=True)
    (d / f"{STEM}.mp4").write_bytes(b"other clip")
    _run(s, lg, FakeReID(predict_frames=1))
    assert all(p.exists() for p in _outputs(s, STEM + "_1"))
    assert (d / f"{STEM}.mp4").read_bytes() == b"other clip"


def test_meta_written_last(env, monkeypatch):
    s, lg, _ = env
    order = []
    real_replace = os.replace
    monkeypatch.setattr("lumipet_nas.clip_processor.os.replace",
                        lambda a, b: (order.append(os.path.basename(b)), real_replace(a, b))[1])
    _run(s, lg, FakeReID(predict_frames=1))
    assert order[-1] == f"{STEM}_meta.json"
    assert len(order) == 5


def test_flush_resumes_partial_move(env, monkeypatch):
    import shutil
    s, lg, _ = env
    real_copy = shutil.copy2
    calls = {"n": 0}

    def flaky(src, dst, *a, **k):
        calls["n"] += 1
        if calls["n"] > 2:
            raise OSError("NAS dropped")
        return real_copy(src, dst, *a, **k)

    monkeypatch.setattr("lumipet_nas.clip_processor.shutil.copy2", flaky)
    proc, status = _run(s, lg, FakeReID(predict_frames=1))
    assert status == "outbox"
    moved = [p for p in _outputs(s) if p.exists()]
    assert len(moved) == 2 and not _outputs(s)[-1].exists()   # meta 는 아직 없음 → 미완성

    monkeypatch.setattr("lumipet_nas.clip_processor.shutil.copy2", real_copy)
    assert proc.flush_outbox() == 1
    d = _outputs(s)[0].parent
    assert sorted(p.name for p in d.iterdir()) == sorted(p.name for p in _outputs(s))


def test_no_tmp_left_on_nas(env):
    s, lg, _ = env
    _run(s, lg, FakeReID(predict_frames=1))
    assert not list(s.nas.results_dir.rglob(".*.tmp"))


def test_retry_keeps_same_stem(env):
    s, lg, _ = env
    d = s.nas.results_dir / "CAM_a" / "2026-11-01"
    d.mkdir(parents=True)
    (d / f"{STEM}.mp4").write_bytes(b"other clip")
    _run(s, lg, FakeReID(predict_error=RuntimeError("first try fails")))
    assert lg.get_clip(KEY).output_stem == STEM + "_1"

    # 1차 시도가 남긴 것처럼 _1 결과 일부가 NAS에 있어도 같은 stem 을 다시 쓴다
    (d / f"{STEM}_1.mp4").write_bytes(b"partial")
    _run(s, lg, FakeReID(predict_frames=1))
    assert all(p.exists() for p in _outputs(s, STEM + "_1"))
    assert not (d / f"{STEM}_2.mp4").exists()


def test_discard_outbox_removes_stem_files(env, monkeypatch):
    s, lg, _ = env
    monkeypatch.setattr("lumipet_nas.clip_processor.shutil.copy2",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
    proc, _ = _run(s, lg, FakeReID(predict_frames=1))
    proc.discard_outbox(KEY)
    assert not list((s.local.state_dir / "outbox").rglob(f"{STEM}*"))


def test_reprocess_overwrites_same_stem(env):
    s, lg, _ = env
    _run(s, lg, FakeReID(predict_frames=1))
    lg.requeue(None)
    reid = FakeReID(predict_frames=2)
    reid.cfg.k = 1
    _, status = _run(s, lg, reid)
    assert status == "done"
    d = _outputs(s)[0].parent
    assert sorted(p.name for p in d.iterdir()) == sorted(p.name for p in _outputs(s))   # _1 생기지 않음
    meta = json.loads(_outputs(s)[-1].read_text())
    assert meta["processed_frames"] == 2
    assert meta["matcher"]["k"] == 1
    assert set(meta["matcher"]) == {"matcher_type", "matcher_index_type", "k", "faiss_nlist", "faiss_nprobe",
                                    "faiss_hnsw_m", "faiss_min_ivf_vectors", "identity_threshold_ratio"}
