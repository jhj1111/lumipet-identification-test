import logging

from lumipet_nas.ledger import Ledger, RegistryDiff, RegistryRow
from lumipet_nas.registry_sync import RegistrySync
from lumipet_nas.scanner import FileEntry
from tests.nas_fakes import FakeReID

DB = "ci_15"


def _e(key):
    return FileEntry(key=key, raw_path="/raw/" + key, size=1, mtime=1.0)


def _setup(tmp_path, policy="cascade", reject=(), ratio=0.3, min_count=10):
    reid = FakeReID(reject=reject)
    lg = Ledger(tmp_path / "l.db")
    return reid, lg, RegistrySync(reid, lg, DB, policy, max_delete_ratio=ratio, guard_min_count=min_count)


def _registered(reid, lg, key, label=None, h=None):
    label = label or key.split("/")[0]
    reid.db["/raw/" + key] = label
    lg.registry_set(DB, key, "/raw/" + key, label, h or ("h-" + key), "registered", size=1, mtime=1.0)
    return RegistryRow(key, "/raw/" + key, label, h or ("h-" + key), "registered", 1, 1.0)


def _rows(lg):
    return {k: (r.label, r.status) for k, r in lg._registry_rows(DB).items()}


def test_added_grouped_by_label(tmp_path):
    reid, lg, sync = _setup(tmp_path, reject=["bad"])
    diff = RegistryDiff(added=[(_e("연이/1.jpg"), "a"), (_e("연이/bad.jpg"), "b"), (_e("탄이/1.jpg"), "c")])
    res = sync.apply(diff)

    calls = [c for c in reid.calls if c[0] == "register_files"]
    assert [sorted(lbl for _, lbl in c[1]) for c in calls] == [["연이", "연이"], ["탄이"]]
    assert _rows(lg) == {"연이/1.jpg": ("연이", "registered"), "연이/bad.jpg": ("연이", "rejected"),
                         "탄이/1.jpg": ("탄이", "registered")}
    assert (res.registered, res.rejected, res.changed_db) == (2, 1, True)


def test_root_file_ignored(tmp_path, caplog):
    reid, lg, sync = _setup(tmp_path)
    with caplog.at_level(logging.WARNING):
        res = sync.apply(RegistryDiff(added=[(_e("1.jpg"), "h")]))
    assert reid.calls == []
    assert res.changed_db is False
    assert "1.jpg" in caplog.text


def test_cascade_delete(tmp_path):
    reid, lg, sync = _setup(tmp_path)
    row = _registered(reid, lg, "연이/1.jpg")
    res = sync.apply(RegistryDiff(deleted=[row]))
    assert ("delete_image", "/raw/연이/1.jpg") in reid.calls
    assert _rows(lg) == {}
    assert res.deleted == 1 and res.changed_db is True


def test_no_action_keeps_db(tmp_path):
    reid, lg, sync = _setup(tmp_path, policy="no_action")
    row = _registered(reid, lg, "연이/1.jpg")
    res = sync.apply(RegistryDiff(deleted=[row]))
    assert "delete_image" not in reid.names()
    assert _rows(lg) == {}
    assert res.changed_db is False


def test_cascade_changed_deletes_then_registers(tmp_path):
    reid, lg, sync = _setup(tmp_path)
    row = _registered(reid, lg, "연이/1.jpg")
    sync.apply(RegistryDiff(changed=[(row, _e("연이/1.jpg"), "new-h")]))
    assert reid.names() == ["delete_image", "register_files"]
    assert lg._registry_rows(DB)["연이/1.jpg"].hash == "new-h"


def test_no_action_changed_registers_only(tmp_path):
    reid, lg, sync = _setup(tmp_path, policy="no_action")
    row = _registered(reid, lg, "연이/1.jpg")
    sync.apply(RegistryDiff(changed=[(row, _e("연이/1.jpg"), "new-h")]))
    assert reid.names() == ["register_files"]


def test_cascade_move(tmp_path):
    reid, lg, sync = _setup(tmp_path)
    row = _registered(reid, lg, "연이/1.jpg", h="h1")
    res = sync.apply(RegistryDiff(moved=[(row, _e("연이2/1.jpg"))]))
    assert ("move_image", "/raw/연이/1.jpg", "/raw/연이2/1.jpg", "연이2") in reid.calls
    assert _rows(lg) == {"연이2/1.jpg": ("연이2", "registered")}
    assert res.moved == 1 and res.changed_db is True


def test_no_action_move_marks_duplicate(tmp_path):
    reid, lg, sync = _setup(tmp_path, policy="no_action")
    row = _registered(reid, lg, "연이/1.jpg", h="h1")
    sync.apply(RegistryDiff(moved=[(row, _e("연이2/1.jpg"))]))
    assert "move_image" not in reid.names()
    assert _rows(lg) == {"연이2/1.jpg": ("연이2", "duplicate")}


def test_move_into_registry_root_is_delete(tmp_path):
    """라벨 폴더 밖(registry 루트)으로 옮긴 사진은 등록 대상이 아니다."""
    reid, lg, sync = _setup(tmp_path)
    row = _registered(reid, lg, "연이/1.jpg", h="h1")
    sync.apply(RegistryDiff(moved=[(row, _e("1.jpg"))]))
    assert ("delete_image", "/raw/연이/1.jpg") in reid.calls
    assert _rows(lg) == {}


def test_guard_blocks_mass_delete(tmp_path, caplog):
    reid, lg, sync = _setup(tmp_path)
    rows = [_registered(reid, lg, f"연이/{i}.jpg") for i in range(10)]
    with caplog.at_level(logging.WARNING):
        res = sync.apply(RegistryDiff(deleted=rows[:4]))
    assert res.held_deletes == 4
    assert "delete_image" not in reid.names()
    assert len(_rows(lg)) == 10
    assert "force-delete" in caplog.text

    res = sync.apply(RegistryDiff(deleted=rows[:4]), force_delete=True)
    assert reid.names().count("delete_image") == 4
    assert len(_rows(lg)) == 6


def test_guard_inactive_below_min_count(tmp_path):
    reid, lg, sync = _setup(tmp_path)
    rows = [_registered(reid, lg, f"연이/{i}.jpg") for i in range(3)]
    res = sync.apply(RegistryDiff(deleted=rows[:2]))
    assert res.held_deletes == 0
    assert reid.names().count("delete_image") == 2


def test_rejected_rows_deleted_without_db_call(tmp_path):
    reid, lg, sync = _setup(tmp_path)
    lg.registry_set(DB, "연이/bad.jpg", "/raw/연이/bad.jpg", "연이", "h", "rejected")
    row = RegistryRow("연이/bad.jpg", "/raw/연이/bad.jpg", "연이", "h", "rejected")
    res = sync.apply(RegistryDiff(deleted=[row]))
    assert reid.calls == []
    assert _rows(lg) == {}
    assert res.changed_db is False


def test_root_file_recorded_as_ignored(tmp_path):
    """루트 파일은 원장에 ignored 로 남겨 매 사이클 경고가 반복되지 않게 한다."""
    reid, lg, sync = _setup(tmp_path)
    sync.apply(RegistryDiff(added=[(_e("1.jpg"), "h")]))
    assert _rows(lg) == {"1.jpg": (None, "ignored")}
