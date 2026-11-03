import csv
import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from lumipet.core.types import BBox, MatchResult, Results
from lumipet_nas.clip_report import (FRAME_COLUMNS, SUMMARY_COLUMNS, FrameCollector, summarize, write_csv,
                                     write_meta)

START = datetime(2026, 11, 1, 18, 53, 11)


def _res(boxes):
    """boxes: [(track_id, cat_id, sim, state, matched_now, (x1,y1,x2,y2))]"""
    return Results(
        orig_img=np.zeros((4, 4, 3), np.uint8), path="",
        boxes=[BBox(*xyxy, conf=0.9, cls=0, track_id=tid) for tid, _, _, _, _, xyxy in boxes],
        match_results=[MatchResult(cat_id=c, similarity=s, is_known=c != "Unknown") for _, c, s, _, _, _ in boxes],
        track_states=[st for _, _, _, st, _, _ in boxes],
        matched_now=[m for _, _, _, _, m, _ in boxes],
    )


def _collect(frames, fps=10.0):
    col = FrameCollector(fps=fps, video_start=START)
    for i, boxes in enumerate(frames, start=1):
        col(i, len(frames), _res(boxes))
    return col.rows


def test_columns_match_spec():
    assert FRAME_COLUMNS == ["frame_idx", "video_ms", "wall_time", "track_id", "x1", "y1", "x2", "y2",
                             "det_conf", "cat_id", "similarity", "is_known", "track_state", "matched_now"]
    assert SUMMARY_COLUMNS == ["track_id", "cat_id", "is_known", "first_seen", "last_seen", "duration_s",
                               "n_frames", "sim_mean", "sim_max", "vote_share", "final_state", "bbox_area_mean"]


def test_frame_rows_columns_and_time():
    rows = _collect([[], [(1, "연이", 0.9, "Locked", True, (0, 0, 10, 20))]])
    assert len(rows) == 1
    r = rows[0]
    assert set(r) == set(FRAME_COLUMNS)
    assert r["frame_idx"] == 2
    assert r["video_ms"] == 100
    assert r["wall_time"] == (START + timedelta(milliseconds=100)).isoformat(timespec="milliseconds")
    assert (r["track_id"], r["cat_id"], r["is_known"], r["track_state"], r["matched_now"]) == (1, "연이", True, "Locked", True)


def test_summary_majority_label():
    box = (0, 0, 10, 10)
    rows = _collect([
        [(1, "연이", 0.8, "Candidate", True, box)],
        [(1, "Unknown", 0.0, "Unknown", True, box)],
        [(1, "연이", 0.9, "Locked", True, box)],
    ])
    (s,) = summarize(rows, START)
    assert s["cat_id"] == "연이" and s["is_known"] is True
    assert s["n_frames"] == 3
    assert s["vote_share"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["sim_mean"] == pytest.approx(0.85)
    assert s["sim_max"] == pytest.approx(0.9)
    assert s["final_state"] == "Locked"
    assert s["first_seen"] == START.isoformat(timespec="milliseconds")
    assert s["duration_s"] == pytest.approx(0.2)
    assert s["bbox_area_mean"] == pytest.approx(100)


def test_summary_all_unknown():
    rows = _collect([[(1, "Unknown", 0.1, "Unknown", True, (0, 0, 1, 1))]])
    (s,) = summarize(rows, START)
    assert s["cat_id"] == "Unknown" and s["is_known"] is False


def test_box_without_track_grouped_minus_one():
    rows = _collect([[(None, "연이", 0.9, None, True, (0, 0, 1, 1))]])
    assert rows[0]["track_id"] == -1
    assert [s["track_id"] for s in summarize(rows, START)] == [-1]


def test_summary_sorted_by_first_seen():
    rows = _collect([[(5, "a", 0.9, "Locked", True, (0, 0, 1, 1))],
                     [(2, "b", 0.9, "Locked", True, (0, 0, 1, 1))]])
    assert [s["track_id"] for s in summarize(rows, START)] == [5, 2]


def test_empty_video_writes_headers_only(tmp_path):
    write_csv(tmp_path / "s.csv", SUMMARY_COLUMNS, summarize([], START))
    write_csv(tmp_path / "f.csv", FRAME_COLUMNS, [])
    assert (tmp_path / "s.csv").read_text().splitlines() == [",".join(SUMMARY_COLUMNS)]
    assert (tmp_path / "f.csv").read_text().splitlines() == [",".join(FRAME_COLUMNS)]


def test_korean_label_roundtrip(tmp_path):
    rows = _collect([[(1, "연이", 0.9, "Locked", True, (0, 0, 1, 1))]])
    write_csv(tmp_path / "f.csv", FRAME_COLUMNS, rows)
    with open(tmp_path / "f.csv", encoding="utf-8", newline="") as f:
        assert next(csv.DictReader(f))["cat_id"] == "연이"


def test_write_meta_keeps_korean(tmp_path):
    write_meta(tmp_path / "m.json", {"registered_labels": ["연이"]})
    text = (tmp_path / "m.json").read_text(encoding="utf-8")
    assert "연이" in text
    assert json.loads(text) == {"registered_labels": ["연이"]}


# --- 사람이 읽는 타임라인 (<stem>_timeline.txt) ------------------------------

def test_timeline_lists_objects_with_video_time(tmp_path):
    from lumipet_nas.clip_report import write_timeline
    box = (0, 0, 10, 10)
    rows = _collect([[(1, "연이", 0.8, "Locked", True, box)]] * 3
                    + [[(1, "연이", 0.8, "Locked", True, box), (2, "Unknown", 0.1, "Unknown", True, box)]],
                    fps=10.0)
    path = tmp_path / "t.txt"
    write_timeline(path, summarize(rows, START), stem="20261101_185311", source_name="clip.mp4",
                   video_start=START, duration_s=12.3)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# 20261101_185311 · clip.mp4"
    assert lines[1] == "# 영상 시작 2026-11-01 18:53:11 · 길이 12.3초 · 검출 2건"
    assert lines[2].startswith("00:00.0 ~ 00:00.3  연이")
    assert "0.3초" in lines[2] and "유사도 0.80" in lines[2]
    assert lines[3].startswith("00:00.3 ~ 00:00.3  미확인")
    assert "유사도" not in lines[3]


def test_timeline_empty_video(tmp_path):
    from lumipet_nas.clip_report import write_timeline
    path = tmp_path / "t.txt"
    write_timeline(path, [], stem="s", source_name="clip.mp4", video_start=START, duration_s=5.0)
    assert path.read_text(encoding="utf-8").splitlines()[-1] == "검출된 개체 없음"


def test_timeline_hour_format():
    from lumipet_nas.clip_report import format_offset
    assert format_offset(3_725_400) == "1:02:05.4"
    assert format_offset(65_400) == "01:05.4"
