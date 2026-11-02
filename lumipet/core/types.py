from dataclasses import dataclass, field
from typing import List, Optional, Union
import numpy as np
import cv2
import zlib

@dataclass
class BBox:
    """Bounding Box representation (x1, y1, x2, y2, confidence, class_id)"""
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0
    cls: int = 0
    track_id: Optional[int] = None

    def to_list(self) -> List[float]:
        return [self.x1, self.y1, self.x2, self.y2, self.conf, self.cls]

    def crop(self, img: np.ndarray) -> np.ndarray:
        """Crop the image based on BBox coordinates."""
        return img[int(self.y1):int(self.y2), int(self.x1):int(self.x2)]

@dataclass
class MatchResult:
    """Result of Re-ID matching for a single detected object."""
    cat_id: str
    similarity: float
    is_known: bool = True

@dataclass
class Results:
    """
    Unified result object containing detection and Re-ID information.
    Similar to Ultralytics Results class.
    """
    orig_img: np.ndarray = field(repr=False)
    path: str
    boxes: List[BBox] = field(default_factory=list)
    embeddings: Optional[np.ndarray] = None  # Shape: (N, D)
    match_results: List[MatchResult] = field(default_factory=list)
    # 박스별 트랙 상태("Unknown" | "Candidate" | "Locked", 트랙 없음은 None)와
    # 이번 프레임에 새로 매칭했는지(False 면 캐시 재사용). ReIdPredictor 가 채운다.
    track_states: List[Optional[str]] = field(default_factory=list)
    matched_now: List[bool] = field(default_factory=list)

    def __len__(self):
        return len(self.boxes)

    @property
    def names(self) -> List[str]:
        """Return list of matched cat IDs."""
        return [m.cat_id for m in self.match_results]

    def plot(
        self,
        show_conf: bool = True,
        show_similarity: bool = True,
        line_thickness: Optional[int] = None,
        font_scale: Optional[float] = None
    ) -> np.ndarray:
        """
        Draw bounding boxes, cat IDs, similarity scores, and confidence on orig_img.
        Returns annotated OpenCV BGR numpy image array.
        """
        if self.orig_img is None:
            raise ValueError("Results object has no orig_img to plot.")

        img = self.orig_img.copy()
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        h, w = img.shape[:2]

        # Dynamic sizing based on image resolution
        thickness = line_thickness if line_thickness is not None else max(1, int(round(min(h, w) * 0.003)))
        f_scale = font_scale if font_scale is not None else max(0.4, min(h, w) * 0.0007)

        for idx, box in enumerate(self.boxes):
            match_res = self.match_results[idx] if idx < len(self.match_results) else None
            cat_id = match_res.cat_id if match_res else "Unknown"
            is_known = match_res.is_known if match_res else False

            # Assign color based on Cat ID hash (or gray for unknown)
            if is_known and cat_id != "Unknown":
                color_hash = zlib.adler32(cat_id.encode("utf-8"))
                color = (
                    int((color_hash & 0xFF0000) >> 16),
                    int((color_hash & 0x00FF00) >> 8),
                    int(color_hash & 0x0000FF)
                )
            else:
                color = (128, 128, 128)  # Gray for Unknown

            x1, y1, x2, y2 = int(box.x1), int(box.y1), int(box.x2), int(box.y2)

            # Draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

            # Construct text label
            label_parts = [cat_id]
            if match_res and show_similarity and match_res.similarity is not None:
                label_parts.append(f"Sim:{match_res.similarity:.2f}")
            if show_conf and box.conf is not None:
                label_parts.append(f"Conf:{box.conf:.2f}")

            label_text = " | ".join(label_parts)

            # Text background rectangle for high contrast
            (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, f_scale, 1)

            if y1 - text_h - baseline - 4 >= 0:
                text_y1 = max(0, y1 - text_h - baseline - 4)
                text_y2 = y1
                text_pos_y = text_y2 - baseline - 2
            else:
                text_y1 = y1
                text_y2 = min(h, y1 + text_h + baseline + 4)
                text_pos_y = text_y2 - baseline - 2

            cv2.rectangle(img, (x1, text_y1), (x1 + text_w + 6, text_y2), color, -1)
            cv2.putText(
                img,
                label_text,
                (x1 + 3, text_pos_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                f_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        return img
