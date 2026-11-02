import unicodedata

import pytest

from lumipet_nas.scanner import ScanError, registry_label, scan_tree

IGNORE = [".*", "._*", "@eaDir", "#recycle", "Thumbs.db", "desktop.ini"]


def _touch(root, rel, data=b"x"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _keys(entries):
    return sorted(e.key for e in entries)


def test_scan_missing_root_raises(tmp_path):
    with pytest.raises(ScanError):
        scan_tree(tmp_path / "gone", ["jpg"], IGNORE)


def test_scan_root_is_file_raises(tmp_path):
    f = _touch(tmp_path, "file.jpg")
    with pytest.raises(ScanError):
        scan_tree(f, ["jpg"], IGNORE)


def test_ignore_patterns(tmp_path):
    for rel in [".DS_Store", "a/._1.jpg", "@eaDir/x.jpg", "a/@eaDir/y.jpg", "#recycle/y.jpg", "a/1.jpg"]:
        _touch(tmp_path, rel)
    assert _keys(scan_tree(tmp_path, ["jpg"], IGNORE)) == ["a/1.jpg"]


def test_extension_filter_case_insensitive(tmp_path):
    _touch(tmp_path, "a/A.JPG")
    _touch(tmp_path, "a/a.txt")
    assert _keys(scan_tree(tmp_path, ["jpg"], IGNORE)) == ["a/A.JPG"]


def test_include_exclude_globs(tmp_path):
    _touch(tmp_path, "P4_x/2026-11-01/a.mp4")
    _touch(tmp_path, "P4_y/2026/11/01/deep/b.mp4")
    _touch(tmp_path, "cam01/2026/08/02/c.mp4")
    _touch(tmp_path, "other/d.mp4")
    keys = _keys(scan_tree(tmp_path, ["mp4"], IGNORE, include=["P4_*/**"], exclude=["cam01/**"]))
    assert keys == ["P4_x/2026-11-01/a.mp4", "P4_y/2026/11/01/deep/b.mp4"]


def test_entry_has_size_and_mtime(tmp_path):
    p = _touch(tmp_path, "a/1.jpg", b"12345")
    (e,) = scan_tree(tmp_path, ["jpg"], IGNORE)
    assert e.size == 5
    assert e.mtime == p.stat().st_mtime


def test_label_is_nfc_normalized(tmp_path):
    _touch(tmp_path, unicodedata.normalize("NFD", "연이") + "/1.jpg")
    (e,) = scan_tree(tmp_path, ["jpg"], IGNORE)
    assert e.key == unicodedata.normalize("NFC", "연이/1.jpg")


def test_raw_path_kept_for_io(tmp_path):
    _touch(tmp_path, unicodedata.normalize("NFD", "연이") + "/1.jpg", b"data")
    (e,) = scan_tree(tmp_path, ["jpg"], IGNORE)
    with open(e.raw_path, "rb") as f:
        assert f.read() == b"data"


def test_registry_label():
    assert registry_label("연이/1.jpg") == "연이"
    assert registry_label("연이/sub/1.jpg") == "연이"
    assert registry_label("1.jpg") is None


def test_file_vanishing_during_scan_is_skipped(tmp_path, monkeypatch):
    """walk 와 stat 사이에 지워진 파일은 정상 상황이다. 사이클 전체를 실패시키지 않는다."""
    import os
    _touch(tmp_path, "a/1.jpg")
    gone = _touch(tmp_path, "a/2.jpg")
    real_stat = os.stat

    def flaky_stat(path, *a, **k):
        if str(path) == str(gone):
            raise FileNotFoundError(path)
        return real_stat(path, *a, **k)

    monkeypatch.setattr("lumipet_nas.scanner.os.stat", flaky_stat)
    assert _keys(scan_tree(tmp_path, ["jpg"], IGNORE)) == ["a/1.jpg"]
