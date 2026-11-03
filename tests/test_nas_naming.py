from datetime import datetime
import pytest
from pathlib import Path

from lumipet_nas.naming import output_dir, output_stem, parse_clip_time, unique_stem

PATTERNS = [
    r"(?P<date>\d{4}-\d{2}-\d{2})/(?P<time>\d{6})",
    r"(?P<date>\d{8})_(?P<time>\d{6})",
]


def test_p4_layout():
    dt, src = parse_clip_time("P4_12a34567b890/2026-11-01/185311_trigger.mp4", PATTERNS, 0.0)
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


# --- 자주 쓰는 날짜 형식 (cfg/default.yaml 의 name_patterns) -----------------

def _default_patterns():
    from tests.nas_fakes import example_settings
    return example_settings().clips.name_patterns


@pytest.mark.parametrize("rel, expected", [
    ("P4_x/2026-11-02/134043_trigger.mp4", datetime(2026, 11, 2, 13, 40, 43)),             # P4 카메라
    ("P4_x/2026-11-02/KakaoTalk_Video_2026-11-02-22-37-03.mp4", datetime(2026, 11, 2, 22, 37, 3)),  # 카카오톡
    ("cam/20261102_223703.mp4", datetime(2026, 11, 2, 22, 37, 3)),                         # strftime %Y%m%d_%H%M%S
    ("cam/VID_20261102_223703.mp4", datetime(2026, 11, 2, 22, 37, 3)),                     # 안드로이드
    ("cam/PXL_20261102_223703123.mp4", datetime(2026, 11, 2, 22, 37, 3)),                  # 밀리초 붙은 형식
    ("cam/2026-11-02/22-37-03.mp4", datetime(2026, 11, 2, 22, 37, 3)),                     # MotionEye 기본
    ("cam/2026-11-02_22-37-03.mp4", datetime(2026, 11, 2, 22, 37, 3)),                     # ISO 비슷한 형식
    ("cam/2026-11-02T22:37:03.mp4", datetime(2026, 11, 2, 22, 37, 3)),                     # ISO 8601
    ("cam/01-20261102223703.mp4", datetime(2026, 11, 2, 22, 37, 3)),                       # motion 기본
    ("cam01/2026/08/02/cam01_20260802_195025.mp4", datetime(2026, 8, 2, 19, 50, 25)),      # 예전 cam01
])
def test_default_patterns_cover_common_formats(rel, expected):
    dt, src = parse_clip_time(rel, _default_patterns(), 0.0)
    assert (dt, src) == (expected, "pattern")


def test_default_patterns_ignore_board_id_digits():
    """보드 ID 의 숫자를 날짜로 오인하지 않는다."""
    _, src = parse_clip_time("P4_12a34567b890/clip.mp4", _default_patterns(), 0.0)
    assert src == "mtime"
