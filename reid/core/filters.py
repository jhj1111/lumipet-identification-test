from typing import Optional

import cv2
import numpy as np


def laplacian_variance(crop: np.ndarray, imgsz: Optional[int] = 384) -> float:
    """선명도 지표. 모델이 실제로 보는 크기로 맞춘 뒤 측정한다.

    Laplacian 분산은 해상도에 의존한다. 같은 피사체라도 크롭이 크면 픽셀 간
    기울기가 완만해져 값이 낮게 나오고, 작은 크롭을 확대하면 값이 높게 나온다.
    실제로 흰 고양이 크롭(1400x1000)이 2.4로 측정되어 흔들림이 없는데도 게이트에
    걸렸다. 추출기 입력 크기로 리사이즈한 뒤 재면 이 편향이 사라진다.

    imgsz=None 이면 원본 해상도에서 측정한다(비교·진단용).
    """
    if crop is None or crop.size == 0:
        return 0.0

    if imgsz:
        crop = cv2.resize(crop, (int(imgsz), int(imgsz)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class ImageQualityFilter:
    """Applies size and blur checking on a cropped region."""

    def __init__(self, min_w: int = 32, min_h: int = 32, blur_th: float = 10.0,
                 blur_imgsz: Optional[int] = 384) -> None:
        self.min_w = min_w
        self.min_h = min_h
        self.blur_th = blur_th
        self.blur_imgsz = blur_imgsz

    def is_valid(self, crop: np.ndarray) -> bool:
        """Return True if crop passes all quality filters, else False."""
        if crop is None or crop.size == 0:
            return False

        # Size check runs on the original crop; resizing first would make it meaningless.
        h, w = crop.shape[:2]
        if w < self.min_w or h < self.min_h:
            return False

        if self.blur_th > 0.0:
            if laplacian_variance(crop, imgsz=self.blur_imgsz) < self.blur_th:
                return False

        return True
