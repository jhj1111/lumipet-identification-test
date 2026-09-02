import cv2
import numpy as np
import pytest

from lumipet.core.filters import ImageQualityFilter, laplacian_variance


def _textured(size, seed=0):
    """일정한 저주파 구조를 가진 이미지. 크기만 다르게 만든다."""
    rng = np.random.default_rng(seed)
    base = np.zeros((size, size, 3), dtype=np.uint8)
    step = max(4, size // 16)
    for i in range(0, size, step * 2):
        base[i:i + step, :, :] = 200
    base = np.clip(base.astype(int) + rng.integers(-8, 9, base.shape), 0, 255).astype(np.uint8)
    return base


def test_laplacian_variance_is_scale_invariant():
    """같은 구조를 해상도만 달리해 담으면 비슷한 값이 나와야 한다.

    원본 해상도에서 재면 큰 이미지일수록 픽셀 간 기울기가 완만해져 분산이
    낮게 나온다. 흰 고양이 크롭(1400x1000)이 blur 2.4로 측정돼 게이트에
    걸린 원인이다.
    """
    small, large = _textured(256), _textured(1400)

    v_small = laplacian_variance(small, imgsz=384)
    v_large = laplacian_variance(large, imgsz=384)
    assert v_large == pytest.approx(v_small, rel=0.5)

    # 원본 해상도로 재면 크게 벌어진다 (정규화가 필요한 이유)
    assert laplacian_variance(large, imgsz=None) < laplacian_variance(small, imgsz=None) * 0.5


def test_blur_of_genuinely_blurred_image_stays_low():
    sharp = _textured(512)
    blurred = cv2.GaussianBlur(sharp, (31, 31), 12)
    assert laplacian_variance(blurred, imgsz=384) < laplacian_variance(sharp, imgsz=384) * 0.2


def test_upscaled_tiny_crop_is_treated_as_blurry():
    """작은 크롭을 384로 확대하면 모델에게는 실제로 흐릿하다."""
    tiny = cv2.resize(_textured(256), (64, 64), interpolation=cv2.INTER_AREA)
    normal = _textured(512)
    assert laplacian_variance(tiny, imgsz=384) < laplacian_variance(normal, imgsz=384)


def test_filter_uses_normalized_blur():
    """같은 크롭이 원본 기준으로는 탈락하고 정규화 기준으로는 통과한다."""
    large = cv2.resize(_textured(256), (1400, 1400), interpolation=cv2.INTER_LINEAR)

    raw = laplacian_variance(large, imgsz=None)
    norm = laplacian_variance(large, imgsz=384)
    assert raw < norm * 0.1

    threshold = (raw + norm) / 2       # 두 측정 방식의 판정이 갈리는 임계값
    assert not ImageQualityFilter(blur_th=threshold, blur_imgsz=None).is_valid(large)
    assert ImageQualityFilter(blur_th=threshold, blur_imgsz=384).is_valid(large)


def test_filter_still_rejects_small_and_blurred():
    f = ImageQualityFilter(min_w=32, min_h=32, blur_th=10.0, blur_imgsz=384)
    assert not f.is_valid(np.zeros((16, 16, 3), dtype=np.uint8))          # 너무 작음
    assert not f.is_valid(np.full((256, 256, 3), 128, dtype=np.uint8))    # 단색 = 에지 없음
    assert f.is_valid(_textured(256))


def test_filter_size_check_uses_original_crop():
    """크기 검사는 리사이즈 전 원본으로 해야 의미가 있다."""
    f = ImageQualityFilter(min_w=64, min_h=64, blur_th=0.0, blur_imgsz=384)
    assert not f.is_valid(_textured(32))
    assert f.is_valid(_textured(128))
