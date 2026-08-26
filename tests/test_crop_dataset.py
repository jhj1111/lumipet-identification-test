"""baselines/training/crop_dataset.py 의 박스 선택·경로 규칙.

검출기 없이 검증 가능한 순수 함수만 다룬다. 실제 크롭 품질은 스크립트가 찍는
통계 보고서로 확인한다(학습 코드 TDD 예외, dev/workflow.md §4).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_MODULE_PATH = Path(__file__).parent.parent / "baselines" / "training" / "crop_dataset.py"
_spec = importlib.util.spec_from_file_location("crop_dataset", _MODULE_PATH)
crop_dataset = importlib.util.module_from_spec(_spec)
# @dataclass 가 정의 시점에 sys.modules 를 참조하므로 실행 전에 등록해 둔다
sys.modules["crop_dataset"] = crop_dataset
_spec.loader.exec_module(crop_dataset)

Detection = crop_dataset.Detection
select_box = crop_dataset.select_box
expand_box = crop_dataset.expand_box
output_path = crop_dataset.output_path


def _box(x1, y1, x2, y2, conf=0.9):
    return Detection(x1, y1, x2, y2, conf)


def test_no_detection_is_reported_not_guessed():
    assert select_box([]) == (None, "no_detection")


def test_single_detection_is_taken():
    assert select_box([_box(0, 0, 10, 10)]) == (0, "single")


def test_dominant_box_wins_over_bystander():
    """주피사체가 곁다리보다 확연히 크면 그걸 쓴다."""
    boxes = [_box(0, 0, 10, 10), _box(0, 0, 100, 100)]
    idx, reason = select_box(boxes)
    assert (idx, reason) == (1, "dominant_area")


def test_comparable_boxes_are_ambiguous_without_prototype():
    """비슷한 크기의 고양이 두 마리는 폴더명만으로 가릴 수 없다."""
    boxes = [_box(0, 0, 100, 100), _box(100, 0, 195, 95)]
    assert select_box(boxes) == (None, "ambiguous")


def test_prototype_resolves_ambiguous_boxes():
    """개체 프로토타입에 가까운 박스를 고른다 — 수동 라벨링을 대신한다."""
    boxes = [_box(0, 0, 100, 100), _box(100, 0, 195, 95)]
    prototype = np.array([0.0, 1.0], dtype=np.float32)
    candidates = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    idx, reason = select_box(boxes, prototype=prototype, candidate_embeddings=candidates)
    assert (idx, reason) == (1, "prototype")


def test_expand_box_tight_margin_matches_deployment():
    """margin=1.0 은 배포의 box.crop 과 같은 타이트 크롭이다."""
    assert expand_box(_box(10, 20, 110, 120), 1.0, 640, 480) == (10, 20, 110, 120)


def test_expand_box_adds_room_for_jitter():
    assert expand_box(_box(100, 100, 200, 200), 1.2, 640, 480) == (90, 90, 210, 210)


def test_expand_box_clamps_to_image_bounds():
    x1, y1, x2, y2 = expand_box(_box(0, 0, 50, 50), 2.0, 60, 40)
    assert (x1, y1) == (0, 0)
    assert (x2, y2) == (60, 40)


def test_output_path_preserves_identity_folder():
    out = output_path(
        Path("datasets/cats/0042/0042_007.JPG"),
        Path("datasets/cats"),
        Path("datasets/cats_cropped"),
    )
    assert out == Path("datasets/cats_cropped/0042/0042_007.jpg")


def test_identities_below_minimum_lists_shortfalls():
    counts = {"0001": 3, "0002": 9, "0003": 1}
    assert crop_dataset.identities_below_minimum(counts, 4) == ["0001", "0003"]


def test_area_ratio_measures_domain_gap():
    """면적 비율이 작을수록 원본 사진과 배포 크롭의 입력 분포 차이가 크다."""
    assert crop_dataset.area_ratio(_box(0, 0, 100, 100), 200, 200) == pytest.approx(0.25)


def test_identities_below_minimum_catches_total_failures():
    """크롭이 한 장도 성공하지 못한 개체는 집계에서 아예 빠지므로 별도로 챙겨야 한다.

    실제로 0174(20장 전부 고양이 2마리 동시 등장)가 전량 실패했는데,
    성공 집계만 보면 존재하지 않는 개체로 취급되어 보고에서 누락됐다.
    """
    counts = {"0001": 9, "0002": 3}          # 0174 는 성공이 0장이라 키 자체가 없다
    all_labels = ["0001", "0002", "0174"]

    assert crop_dataset.identities_below_minimum(counts, 4) == ["0002"]
    assert crop_dataset.identities_below_minimum(counts, 4, all_labels) == ["0002", "0174"]
