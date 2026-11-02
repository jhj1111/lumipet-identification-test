import os
import sqlite3

import pytest

from lumipet_nas.db_mirror import push, restore_if_missing


def _make_db(path, rows):
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE IF NOT EXISTS t (v INTEGER)")
    conn.execute("DELETE FROM t")
    conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(rows)])
    conn.commit()
    conn.close()


def _count(path):
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute("SELECT COUNT(*) FROM t").fetchone()[0]
    finally:
        conn.close()


def test_push_creates_consistent_copy(tmp_path):
    local = tmp_path / "local.db"
    _make_db(local, 3)
    nas = tmp_path / "nas" / "ci_15.db"
    nas.parent.mkdir()
    push(local, nas)
    assert _count(nas) == 3
    assert [p.name for p in nas.parent.iterdir()] == ["ci_15.db"]


def test_push_creates_parent_dir(tmp_path):
    local = tmp_path / "local.db"
    _make_db(local, 1)
    nas = tmp_path / "a" / "b" / "ci_15.db"
    push(local, nas)
    assert _count(nas) == 1


def test_push_failure_leaves_previous_copy(tmp_path, monkeypatch):
    local = tmp_path / "local.db"
    nas = tmp_path / "nas" / "ci_15.db"
    _make_db(local, 1)
    push(local, nas)
    _make_db(local, 5)

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("lumipet_nas.db_mirror.os.replace", boom)
    with pytest.raises(OSError):
        push(local, nas)
    assert _count(nas) == 1
    assert [p.name for p in nas.parent.iterdir()] == ["ci_15.db"]


def test_restore_only_when_local_missing(tmp_path):
    local = tmp_path / "emb" / "ci_15.db"
    nas = tmp_path / "nas" / "ci_15.db"
    assert restore_if_missing(local, nas) is False   # 둘 다 없음

    nas.parent.mkdir()
    _make_db(nas, 4)
    assert restore_if_missing(local, nas) is True
    assert _count(local) == 4

    _make_db(nas, 9)
    assert restore_if_missing(local, nas) is False
    assert _count(local) == 4
