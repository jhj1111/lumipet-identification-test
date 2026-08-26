"""벤치마크 빌더의 순수 함수.

패키지 모듈이므로 일반 import 로 테스트한다. baselines/ 에 두었다면
importlib.util.spec_from_file_location 우회가 필요했다.
"""
import pytest

from reid.benchmark import build


def test_representative_frames_picks_first_middle_last():
    """트랙 도중 다른 개체로 넘어가는 ID drift 를 눈으로 잡으려면 3장이 필요하다."""
    assert build.representative_frames([0, 3, 6, 9, 12], n=3) == [0, 6, 12]


def test_representative_frames_handles_short_track():
    assert build.representative_frames([4], n=3) == [4]
    assert build.representative_frames([4, 7], n=3) == [4, 7]


def test_representative_frames_returns_sorted_unique():
    assert build.representative_frames([9, 0, 6, 3], n=3) == [0, 6, 9]


def test_label_template_has_empty_string_per_track():
    """사람이 채울 자리를 빈 문자열로 남긴다. 빈 값이 남아 있으면 build 단계가 거부한다."""
    tmpl = build.label_template({"lulu_02": [1, 14], "lulu_04": [9]})
    assert tmpl == {"lulu_02": {"1": "", "14": ""}, "lulu_04": {"9": ""}}


def test_eligible_tracks_drops_noise():
    """한두 프레임짜리 트랙은 판정 대상이 아니다."""
    assert build.eligible_tracks({1: 120, 2: 3, 7: 40}, min_detections=5) == [1, 7]


def test_manifest_record_shape():
    rec = build.manifest_record("lulu_02", 612, 14, "lulu", (120, 88, 305, 260), 0.91, 84213.5)
    assert rec == {
        "video": "lulu_02", "frame": 612, "track_id": 14, "label": "lulu",
        "file": "crops/lulu_02/f000612_t014.png",
        "bbox": [120, 88, 305, 260], "conf": 0.91, "weight": 84213.5, "covered": 0.0,
    }


def test_validate_labels_rejects_blank():
    """빈 라벨이 남은 채로 build 를 돌리면 조용히 크롭이 누락된다."""
    with pytest.raises(ValueError, match="lulu_02"):
        build.validate_labels({"lulu_02": {"1": "lulu", "14": ""}})


def test_validate_labels_accepts_known_values():
    build.validate_labels({"lulu_02": {"1": "lulu", "14": "skip", "9": "unknown_a"}})


# --- 화면 전환에서 트랙 쪼개기 -------------------------------------------
# 편집 영상은 화면이 순식간에 바뀌면서 추적기가 ID 를 이어버린다. 한 트랙 안에
# 서로 다른 개체가 섞이면 검증 세트가 오염되므로 전환 지점에서 끊는다.

def test_build_segment_map_leaves_untouched_tracks_alone():
    """전환을 가로지르지 않는 트랙은 ID 를 유지해야 기존 라벨이 살아남는다."""
    frames = {3: [0, 6, 12], 7: [200, 206]}
    seg = build.build_segment_map(frames, cuts=[100])
    assert seg == {}


def test_build_segment_map_splits_crossing_track():
    frames = {1: [0, 6, 12, 200, 206]}
    seg = build.build_segment_map(frames, cuts=[100])

    assert list(seg) == [1]
    # 최대 트랙 ID 가 1 이므로 다음 구간은 2 를 받는다
    assert seg[1] == [(0, 1), (100, 2)]


def test_build_segment_map_new_ids_do_not_collide():
    """새 ID 는 기존 최대 ID 보다 커야 한다."""
    frames = {1: [0, 200], 7: [0, 200]}
    seg = build.build_segment_map(frames, cuts=[100])
    new_ids = [nid for spans in seg.values() for _, nid in spans]
    assert min(i for i in new_ids if i not in (1, 7)) > 7
    assert len(set(new_ids)) == len(new_ids)


def test_build_segment_map_handles_multiple_cuts():
    frames = {2: [0, 50, 150, 250]}
    seg = build.build_segment_map(frames, cuts=[100, 200])
    assert [start for start, _ in seg[2]] == [0, 100, 200]
    assert len({nid for _, nid in seg[2]}) == 3


def test_remap_track_assigns_frames_to_segments():
    seg = {1: [(0, 1), (100, 8)]}
    assert build.remap_track(seg, 1, 0) == 1
    assert build.remap_track(seg, 1, 99) == 1
    assert build.remap_track(seg, 1, 100) == 8
    assert build.remap_track(seg, 1, 500) == 8


def test_remap_track_passes_through_unsplit_tracks():
    assert build.remap_track({1: [(0, 1), (100, 8)]}, 5, 123) == 5


def test_detect_scene_cuts_finds_hard_cut(tmp_path):
    """단색 두 구간을 이어붙인 영상에서 경계를 잡아야 한다."""
    import cv2
    import numpy as np

    path = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 64))
    for _ in range(30):
        w.write(np.full((64, 64, 3), 20, np.uint8))
    for _ in range(30):
        w.write(np.full((64, 64, 3), 220, np.uint8))
    w.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("이 환경의 OpenCV 빌드가 mp4 쓰기를 지원하지 않는다")

    cuts = build.detect_scene_cuts(path)

    assert len(cuts) == 1
    assert 28 <= cuts[0] <= 32


def test_detect_scene_cuts_returns_nothing_for_static_clip(tmp_path):
    import cv2
    import numpy as np

    path = tmp_path / "static.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 64))
    for _ in range(40):
        w.write(np.full((64, 64, 3), 128, np.uint8))
    w.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("이 환경의 OpenCV 빌드가 mp4 쓰기를 지원하지 않는다")

    assert build.detect_scene_cuts(path) == []


def test_missing_label_entry_is_reported():
    """라벨 파일에 없는 트랙은 조용히 버려진다. 그 전에 멈춰야 한다.

    몽타주를 만든 뒤 스캔을 다시 하면 트랙 구성이 달라질 수 있어서, 라벨 파일이
    최신 트랙 집합을 덮고 있는지 확인해야 한다.
    """
    with pytest.raises(ValueError, match="t7"):
        build.check_label_coverage(
            video="lulu_04",
            labels={"1": "lulu"},
            track_counts={1: 50, 7: 40, 9: 2},
            min_detections=5,
        )


def test_label_coverage_ignores_noise_tracks():
    """검출 수가 모자란 트랙은 애초에 판정 대상이 아니다."""
    build.check_label_coverage(
        video="lulu_04", labels={"1": "lulu"},
        track_counts={1: 50, 9: 2}, min_detections=5,
    )


# --- 공간 혼입: 한 크롭에 다른 개체가 함께 잡히는 경우 ---------------------
# t39 처럼 chuchu 크롭 안에 lulu 가 들어 있으면 그 크롭은 genuine 으로도
# impostor 로도 쓸 수 없다. 사람이 일일이 찾지 않도록 자동으로 표시한다.

def test_covered_fraction_zero_without_others():
    assert build.covered_fraction((0, 0, 10, 10), []) == 0.0


def test_covered_fraction_zero_when_disjoint():
    assert build.covered_fraction((0, 0, 10, 10), [(20, 20, 30, 30)]) == 0.0


def test_covered_fraction_counts_contained_box():
    """10x10 크롭 안에 5x10 박스가 들어오면 절반이 덮인다."""
    assert build.covered_fraction((0, 0, 10, 10), [(0, 0, 5, 10)]) == pytest.approx(0.5)


def test_covered_fraction_takes_max_over_others():
    ratio = build.covered_fraction((0, 0, 10, 10),
                                   [(0, 0, 2, 10), (0, 0, 8, 10)])
    assert ratio == pytest.approx(0.8)


def test_covered_fraction_clips_to_crop_bounds():
    """크롭 밖으로 나가는 부분은 세지 않는다."""
    assert build.covered_fraction((0, 0, 10, 10), [(5, 5, 100, 100)]) == pytest.approx(0.25)


def test_covered_fraction_handles_degenerate_box():
    assert build.covered_fraction((5, 5, 5, 5), [(0, 0, 10, 10)]) == 0.0


def test_contaminated_rate_counts_frames_over_threshold():
    """혼입 비율이 아니라 '혼입된 프레임의 비율'을 본다. 한두 프레임은 스치는 것일 뿐이다."""
    assert build.contaminated_rate([0.0, 0.1, 0.4, 0.6], threshold=0.25) == pytest.approx(0.5)
    assert build.contaminated_rate([], threshold=0.25) == 0.0


# --- fps 가 다른 영상의 샘플링 간격 ---------------------------------------
# 60fps 영상에 30fps 기준 stride 를 그대로 쓰면 2배로 뽑혀 크롭 수가 과대 대표되고,
# 누적 창이 덮는 실제 시간도 절반이 된다. 배포와 같은 시간 간격으로 맞춘다.

def test_stride_for_fps_matches_target_rate():
    assert build.stride_for_fps(30.0, hz=5.0) == 6
    assert build.stride_for_fps(60.0, hz=5.0) == 12


def test_stride_for_fps_never_returns_zero():
    """fps 를 못 읽거나 목표 Hz 가 fps 보다 높아도 매 프레임은 뽑아야 한다."""
    assert build.stride_for_fps(0.0, hz=5.0) == 1
    assert build.stride_for_fps(30.0, hz=60.0) == 1


def test_stride_for_fps_rounds_to_nearest():
    assert build.stride_for_fps(29.97, hz=5.0) == 6


def test_missing_video_is_reported():
    """cv2.VideoCapture 는 없는 경로에서도 예외를 내지 않는다. 0 크롭으로 조용히 끝난다."""
    with pytest.raises(FileNotFoundError, match="nope"):
        build.check_video_exists("datasets/cream_heroes/nope.mp4")


def test_existing_video_passes():
    build.check_video_exists("datasets/cream_heroes/lulu_01.mp4")


def test_gallery_coverage_reports_identity_with_no_rows():
    """등록 게이트를 전부 탈락한 개체는 갤러리에서 사라지고, 그러면 평가에서 조용히 빠진다.

    운영 등록은 Tier-2 fallback 으로 최대 3장을 구제하므로 그 개체는 실제로 등록되어 있다.
    """
    with pytest.raises(ValueError, match="titi"):
        build.check_gallery_coverage(source_labels=["lulu", "titi"],
                                     gallery_counts={"lulu": 5})


def test_gallery_coverage_passes_when_all_present():
    build.check_gallery_coverage(source_labels=["lulu", "titi"],
                                 gallery_counts={"lulu": 5, "titi": 3})
