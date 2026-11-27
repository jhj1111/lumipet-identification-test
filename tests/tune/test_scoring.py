"""채점 테스트. T = 프레임 1~100 (FrameCollector 1 기반) = presence 0 기반 [0, 100)."""
import numpy as np
import pytest

from lumipet_tune.presence import Presence
from lumipet_tune.scoring import (
    OUT_MIS, OUT_CORRECT, OUT_UNDETECTED, OUT_UNKNOWN,
    ScoreError, classify_frames, frame_to_index, score_video,
)

TRUTH = "nabi"


def pres(intervals=((0, 100),), n=200):
    return Presence("v.mp4", 10.0, n, list(intervals), "auto", "h")


def rows_for(tid, first, last, cat=TRUTH, known=True):
    return [{"frame_idx": f, "track_id": tid, "cat_id": cat, "is_known": known}
            for f in range(first, last + 1)]


def summ(*specs):
    return [{"track_id": t, "cat_id": c, "is_known": k} for t, c, k in specs]


def run(rows, summary, p=None):
    return score_video(rows, summary, p or pres(), TRUTH)


def test_frame_to_index_is_one_based():
    assert frame_to_index(1) == 0
    assert frame_to_index(100) == 99


def test_all_correct():
    s = run(rows_for(1, 1, 100), summ((1, TRUTH, True)))
    assert (s.T_frames, s.correct_frames, s.mis_frames) == (100, 100, 0)
    assert s.miss_rate == 0 and s.mis_rate == 0 and s.correct_rate == 1


def test_one_based_alignment_edges():
    # 프레임 101 은 T 밖 (index 100), 프레임 1 은 T 안 (index 0)
    s = run(rows_for(1, 1, 1) + rows_for(1, 101, 101), summ((1, TRUTH, True)))
    assert s.correct_frames == 1


def test_undetected_counts_as_miss():
    s = run(rows_for(1, 1, 60), summ((1, TRUTH, True)))
    assert s.miss_undetected_frames == 40 and s.miss_rate == 0.4


def test_unknown_track():
    s = run(rows_for(1, 1, 100, "Unknown", False), summ((1, "Unknown", False)))
    assert s.miss_unknown_frames == 100 and s.n_unknown_records == 1


def test_overlap_counted_once():
    rows = rows_for(1, 1, 80) + rows_for(2, 41, 100)
    s = run(rows, summ((1, TRUTH, True), (2, TRUTH, True)))
    assert s.correct_frames == 100


def test_track_covers_only_frames_with_rows_not_span():
    rows = rows_for(1, 1, 10) + rows_for(1, 91, 100)
    s = run(rows, summ((1, TRUTH, True)))
    assert s.correct_frames == 20 and s.miss_undetected_frames == 80


def test_correct_and_wrong_same_frame_is_mis():
    rows = rows_for(1, 1, 100) + rows_for(2, 1, 50, "tom")
    s = run(rows, summ((1, TRUTH, True), (2, "tom", True)))
    assert s.mis_frames == 50 and s.correct_frames == 50
    assert s.n_mis_records == 1


def test_wrong_beats_unknown_and_correct_beats_unknown():
    rows = rows_for(1, 1, 20, "Unknown", False) + rows_for(2, 1, 10, "tom") \
        + rows_for(3, 11, 20)
    p = pres(((0, 20),))
    out = classify_frames(rows, summ((1, "Unknown", False), (2, "tom", True), (3, TRUTH, True)),
                          TRUTH, p.mask())
    assert set(out[:10]) == {OUT_MIS} and set(out[10:20]) == {OUT_CORRECT}
    assert out[20] == OUT_UNDETECTED


def test_outside_T_wrong_record():
    base = run(rows_for(1, 1, 100), summ((1, TRUTH, True)))
    s = run(rows_for(1, 1, 100) + rows_for(2, 120, 130, "tom"),
            summ((1, TRUTH, True), (2, "tom", True)))
    assert s.mis_records_outside == 1 and s.n_mis_records == 1
    assert s.mis_rate == base.mis_rate == 0
    assert s.n_detections == 100 + 11


def test_wrong_track_partly_inside_not_outside():
    s = run(rows_for(2, 95, 110, "tom"), summ((2, "tom", True)))
    assert s.mis_records_outside == 0


def test_no_track_rows_grouped_like_summary():
    rows = rows_for(-1, 1, 100)
    s = run(rows, summ((-1, TRUTH, True)))
    assert s.correct_frames == 100 and s.n_records == 1


def test_rates_sum_to_one():
    rows = rows_for(1, 1, 30) + rows_for(2, 31, 50, "tom") + rows_for(3, 51, 70, "Unknown", False)
    s = run(rows, summ((1, TRUTH, True), (2, "tom", True), (3, "Unknown", False)))
    assert s.mis_rate + s.miss_rate + s.correct_rate == pytest.approx(1)
    assert s.correct_frames + s.mis_frames + s.miss_unknown_frames + s.miss_undetected_frames == 100


def test_zero_T_raises():
    with pytest.raises(ScoreError, match="v.mp4"):
        run([], [], pres(()))


def test_cluster_se_zero_when_single_cluster_uniform():
    s = run(rows_for(1, 1, 100), summ((1, TRUTH, True)))
    assert s.se_mis == 0 and s.se_miss == 0


def test_cluster_se_positive_with_mixed_tracks():
    rows = rows_for(1, 1, 50) + rows_for(2, 51, 100, "tom")
    s = run(rows, summ((1, TRUTH, True), (2, "tom", True)))
    # 클러스터 2개, y=(0,50), t=(50,50), r=.5 → sqrt(2*(25^2+25^2))/100 = 0.5
    assert s.se_mis == pytest.approx(0.5)
    assert s.se_miss == 0


def test_cluster_overlap_goes_to_lowest_track_id():
    rows = rows_for(2, 1, 100) + rows_for(1, 1, 50, "tom")
    s = run(rows, summ((1, "tom", True), (2, TRUTH, True)))
    # 트랙 1 이 1~50 소유, 트랙 2 가 51~100 소유. mis 는 1~50 전체
    assert s.se_mis == pytest.approx(0.5)


def test_undetected_runs_are_separate_clusters():
    rows = rows_for(1, 11, 20) + rows_for(1, 31, 40)
    s = run(rows, summ((1, TRUTH, True)))
    # 클러스터: 트랙1(20프레임, miss 0), 미검출 런 10/10/60 → 3개 런 (1-10, 21-30, 41-100)
    assert s.miss_undetected_frames == 80
    assert s.se_miss > 0
