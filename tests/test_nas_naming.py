from datetime import datetime
from pathlib import Path

from lumipet_nas.naming import output_dir, output_stem, parse_clip_time, unique_stem

PATTERNS = [
    r"(?P<date>\d{4}-\d{2}-\d{2})/(?P<time>\d{6})",
    r"(?P<date>\d{8})_(?P<time>\d{6})",
]


def test_p4_layout():
    dt, src = parse_clip_time("P4_98a31681a504/2026-11-01/185311_trigger.mp4", PATTERNS, 0.0)
    assert dt == datetime(2026, 11, 1, 18, 53, 11)
    assert src == "pattern"


def test_cam01_layout():
    dt, src = parse_clip_time("cam01/2026/08/02/cam01_20260802_195025.mp4", PATTERNS, 0.0)
    assert dt == datetime(2026, 8, 2, 19, 50, 25)
    assert src == "pattern"


def test_fallback_to_mtime():
    mtime = 1_700_000_000.0
    dt, src = parse_clip_time("P4_x/clip.mp4", PATTERNS, mtime)
    assert dt == datetime.fromtimestamp(mtime)
    assert src == "mtime"


def test_invalid_date_falls_back_to_mtime():
    dt, src = parse_clip_time("P4_x/2026-13-45/999999_trigger.mp4", PATTERNS, 0.0)
    assert src == "mtime"


def test_output_stem_format():
    assert output_stem(datetime(2026, 11, 1, 18, 53, 11)) == "20261101_185311"


def test_output_dir_mirrors_tree():
    assert output_dir(Path("/r"), "P4_a/2026-11-01/185311_trigger.mp4") == Path("/r/P4_a/2026-11-01")


def test_collision_appends_suffix(tmp_path):
    assert unique_stem(tmp_path, "20261101_185311") == "20261101_185311"
    (tmp_path / "20261101_185311.mp4").write_bytes(b"")
    assert unique_stem(tmp_path, "20261101_185311") == "20261101_185311_1"
    assert unique_stem(tmp_path, "20261101_185311", taken={"20261101_185311_1"}) == "20261101_185311_2"


def test_collision_ignores_prefix_lookalikes(tmp_path):
    (tmp_path / "20261101_1853110.mp4").write_bytes(b"")
    assert unique_stem(tmp_path, "20261101_185311") == "20261101_185311"


def test_unique_stem_missing_dir(tmp_path):
    assert unique_stem(tmp_path / "nope", "s") == "s"
