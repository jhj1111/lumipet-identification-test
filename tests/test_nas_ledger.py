from lumipet_nas.ledger import Ledger
from lumipet_nas.scanner import FileEntry


def _e(key, size=1, mtime=100.0):
    return FileEntry(key=key, raw_path="/raw/" + key, size=size, mtime=mtime)


def _ledger(tmp_path, max_attempts=3):
    return Ledger(tmp_path / "ledger.db", max_attempts=max_attempts)


# --- 안정화 ------------------------------------------------------------------

def test_new_file_stable_after_window(tmp_path):
    lg = _ledger(tmp_path)
    assert lg.stable("clips", [_e("a.mp4")], stable_s=10, now=0) == []
    assert lg.stable("clips", [_e("a.mp4")], stable_s=10, now=5) == []
    assert [e.key for e in lg.stable("clips", [_e("a.mp4")], stable_s=10, now=11)] == ["a.mp4"]


def test_growing_file_not_stable(tmp_path):
    lg = _ledger(tmp_path)
    lg.stable("clips", [_e("a.mp4", size=1)], stable_s=10, now=0)
    assert lg.stable("clips", [_e("a.mp4", size=2)], stable_s=10, now=11) == []
    assert lg.stable("clips", [_e("a.mp4", size=2)], stable_s=10, now=20) == []
    assert len(lg.stable("clips", [_e("a.mp4", size=2)], stable_s=10, now=21)) == 1


def test_vanished_file_forgotten(tmp_path):
    lg = _ledger(tmp_path)
    lg.stable("clips", [_e("a.mp4")], stable_s=10, now=0)
    lg.stable("clips", [], stable_s=10, now=5)
    assert lg.stable("clips", [_e("a.mp4")], stable_s=10, now=11) == []


def test_stable_scopes_are_independent(tmp_path):
    lg = _ledger(tmp_path)
    lg.stable("clips", [_e("a")], stable_s=10, now=0)
    assert lg.stable("registry", [_e("a")], stable_s=10, now=11) == []


# --- registry diff -----------------------------------------------------------

HASHES = {"/raw/x/1.jpg": "h1", "/raw/x/2.jpg": "h2", "/raw/y/1.jpg": "h1", "/raw/x/3.jpg": "h3"}


def _hasher(calls=None):
    def h(path):
        if calls is not None:
            calls.append(path)
        return HASHES[path]
    return h


def test_diff_added_deleted_changed(tmp_path):
    lg = _ledger(tmp_path)
    lg.registry_set("db", "x/2.jpg", "/raw/x/2.jpg", "x", "old-h2", "registered", size=1, mtime=100.0)
    lg.registry_set("db", "x/9.jpg", "/raw/x/9.jpg", "x", "h9", "registered", size=1, mtime=100.0)

    diff = lg.registry_diff("db", [_e("x/1.jpg"), _e("x/2.jpg", size=5)], _hasher())

    assert [(e.key, h) for e, h in diff.added] == [("x/1.jpg", "h1")]
    assert [r.key for r in diff.deleted] == ["x/9.jpg"]
    assert [(r.key, e.key, h) for r, e, h in diff.changed] == [("x/2.jpg", "x/2.jpg", "h2")]
    assert diff.moved == []


def test_diff_skips_hash_for_unchanged(tmp_path):
    lg = _ledger(tmp_path)
    lg.registry_set("db", "x/1.jpg", "/raw/x/1.jpg", "x", "h1", "registered", size=1, mtime=100.0)
    calls = []
    diff = lg.registry_diff("db", [_e("x/1.jpg")], _hasher(calls))
    assert calls == []
    assert not (diff.added or diff.deleted or diff.changed or diff.moved)


def test_diff_touch_without_content_change_is_not_changed(tmp_path):
    lg = _ledger(tmp_path)
    lg.registry_set("db", "x/1.jpg", "/raw/x/1.jpg", "x", "h1", "registered", size=1, mtime=100.0)
    diff = lg.registry_diff("db", [_e("x/1.jpg", mtime=200.0)], _hasher())
    assert diff.changed == []
    calls = []
    lg.registry_diff("db", [_e("x/1.jpg", mtime=200.0)], _hasher(calls))
    assert calls == []   # 새 mtime 이 기록되어 다음엔 해시를 다시 읽지 않는다


def test_diff_detects_move_by_hash(tmp_path):
    lg = _ledger(tmp_path)
    lg.registry_set("db", "x/1.jpg", "/raw/x/1.jpg", "x", "h1", "registered", size=1, mtime=100.0)
    diff = lg.registry_diff("db", [_e("y/1.jpg")], _hasher())
    assert [(r.key, e.key) for r, e in diff.moved] == [("x/1.jpg", "y/1.jpg")]
    assert diff.added == [] and diff.deleted == []


def test_diff_scoped_by_db_name(tmp_path):
    lg = _ledger(tmp_path)
    lg.registry_set("ci_15", "x/1.jpg", "/raw/x/1.jpg", "x", "h1", "registered", size=1, mtime=100.0)
    diff = lg.registry_diff("ci_16", [_e("x/1.jpg")], _hasher())
    assert [e.key for e, _ in diff.added] == ["x/1.jpg"]


def test_registry_count_and_remove(tmp_path):
    lg = _ledger(tmp_path)
    lg.registry_set("db", "a", "/raw/a", "x", "h", "registered")
    lg.registry_set("db", "b", "/raw/b", "x", "h2", "rejected")
    assert lg.registry_count("db") == 1
    assert lg.registry_count("db", status="rejected") == 1
    lg.registry_remove("db", "a")
    assert lg.registry_count("db") == 0


# --- clip 큐 -----------------------------------------------------------------

def test_enqueue_idempotent(tmp_path):
    lg = _ledger(tmp_path)
    assert lg.enqueue_clips([_e("a.mp4"), _e("b.mp4")]) == 2
    assert lg.enqueue_clips([_e("a.mp4")]) == 0
    assert lg.status_counts() == {"pending": 2}


def test_queue_oldest_first_and_processing(tmp_path):
    lg = _ledger(tmp_path)
    lg.enqueue_clips([_e("new.mp4", mtime=200.0), _e("old.mp4", mtime=100.0)])
    clip = lg.next_clip()
    assert clip.key == "old.mp4"
    assert clip.raw_path == "/raw/old.mp4"
    assert clip.status == "processing"
    assert lg.status_counts() == {"pending": 1, "processing": 1}


def test_next_clip_atomic(tmp_path):
    lg = _ledger(tmp_path)
    lg.enqueue_clips([_e("a.mp4", mtime=1.0), _e("b.mp4", mtime=2.0)])
    assert lg.next_clip().key != lg.next_clip().key
    assert lg.next_clip() is None


def test_retry_until_failed(tmp_path):
    lg = _ledger(tmp_path, max_attempts=3)
    lg.enqueue_clips([_e("a.mp4")])
    for expected in ["pending", "pending", "failed"]:
        clip = lg.next_clip()
        lg.mark_clip(clip.key, "retry", error="boom")
        assert lg.status_counts().get(expected) == 1
    (failed,) = lg.clips_by_status("failed")
    assert failed.attempts == 3
    assert failed.last_error == "boom"


def test_retry_failed_requeues(tmp_path):
    lg = _ledger(tmp_path, max_attempts=1)
    lg.enqueue_clips([_e("a.mp4")])
    lg.mark_clip(lg.next_clip().key, "retry", error="x")
    assert lg.retry_failed() == 1
    clip = lg.next_clip()
    assert clip.key == "a.mp4" and clip.attempts == 0


def test_retry_reuses_stem(tmp_path):
    lg = _ledger(tmp_path)
    lg.enqueue_clips([_e("a.mp4")])
    lg.mark_clip(lg.next_clip().key, "retry", output_stem="20261101_185311_1")
    assert lg.next_clip().output_stem == "20261101_185311_1"


def test_mark_done_keeps_stem(tmp_path):
    lg = _ledger(tmp_path)
    lg.enqueue_clips([_e("a.mp4")])
    lg.mark_clip("a.mp4", "processing", output_stem="s")
    lg.mark_clip("a.mp4", "done")
    (row,) = lg.clips_by_status("done")
    assert row.output_stem == "s"


def test_reset_inflight_returns_to_pending(tmp_path):
    lg = _ledger(tmp_path)
    lg.enqueue_clips([_e("a.mp4"), _e("b.mp4")])
    lg.next_clip()
    assert lg.reset_inflight() == ["a.mp4"]
    assert lg.status_counts() == {"pending": 2}


def test_ledger_persists_across_instances(tmp_path):
    lg = _ledger(tmp_path)
    lg.enqueue_clips([_e("a.mp4")])
    lg.close()
    assert _ledger(tmp_path).status_counts() == {"pending": 1}


def test_diff_unreadable_file_is_neither_added_nor_deleted(tmp_path):
    """해시를 못 읽은 파일(업로드 직후 잠김 등)은 이번 사이클에서 건너뛴다. 삭제로 오판하지 않는다."""
    lg = _ledger(tmp_path)
    lg.registry_set("db", "x/1.jpg", "/raw/x/1.jpg", "x", "h1", "registered", size=1, mtime=100.0)

    def broken(path):
        raise OSError("locked")

    diff = lg.registry_diff("db", [_e("x/1.jpg", size=9), _e("x/new.jpg")], broken)
    assert diff.empty()


def test_get_clip(tmp_path):
    lg = _ledger(tmp_path)
    lg.enqueue_clips([_e("a.mp4")])
    assert lg.get_clip("a.mp4").status == "pending"
    assert lg.get_clip("zz.mp4") is None


def test_diff_unstable_existing_file_is_unchanged(tmp_path):
    """수정 중(아직 안정화 전)인 기존 사진은 삭제도 변경도 아니다."""
    lg = _ledger(tmp_path)
    lg.registry_set("db", "x/1.jpg", "/raw/x/1.jpg", "x", "h1", "registered", size=1, mtime=100.0)
    calls = []
    diff = lg.registry_diff("db", [], _hasher(calls), unstable={"x/1.jpg"})
    assert diff.empty() and calls == []


def test_requeue_by_pattern_keeps_stem(tmp_path):
    lg = _ledger(tmp_path)
    lg.enqueue_clips([_e("CAM_a/d/1.mp4"), _e("CAM_a/d/2.mp4"), _e("CAM_b/d/3.mp4")])
    for _ in range(3):
        c = lg.next_clip()
        lg.mark_clip(c.key, "done", output_stem="stem-" + c.key[-5])
    lg.mark_clip("CAM_b/d/3.mp4", "retry", error="x")   # 실패 이력이 있어도 다시 처리

    assert lg.requeue("CAM_a/*") == 2
    assert lg.status_counts() == {"pending": 3}
    assert lg.get_clip("CAM_a/d/1.mp4").output_stem == "stem-1"
    assert lg.get_clip("CAM_b/d/3.mp4").attempts == 1   # 패턴 밖은 그대로


def test_requeue_all_skips_processing(tmp_path):
    lg = _ledger(tmp_path)
    lg.enqueue_clips([_e("a.mp4", mtime=1.0), _e("b.mp4", mtime=2.0)])
    lg.mark_clip(lg.next_clip().key, "done")
    lg.next_clip()                                    # b 는 처리 중
    assert lg.requeue(None) == 1
    assert lg.get_clip("b.mp4").status == "processing"
    assert lg.get_clip("a.mp4").attempts == 0
