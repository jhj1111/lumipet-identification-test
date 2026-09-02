import cv2
import numpy as np
from typing import List
from lumipet.core.types import BBox

def align_crop(crop: np.ndarray, method: str = "moments") -> np.ndarray:
    if crop is None or crop.size == 0 or method != "moments":
        return crop
        
    try:
        h, w = crop.shape[:2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Otsu Thresholding
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Moments
        M = cv2.moments(thresh)
        
        denom = M["mu20"] - M["mu02"]
        if abs(denom) < 1e-6 and abs(M["mu11"]) < 1e-6:
            return crop
            
        # Calculate principal orientation angle theta
        theta = 0.5 * np.arctan2(2 * M["mu11"], denom)
        angle = np.degrees(theta)
        
        # Perform Rotation around center
        center = (w // 2, h // 2)
        rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(crop, rot_matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return rotated
    except Exception:
        return crop

def get_multi_scale_crops(img: np.ndarray, bbox: BBox, factors: List[float]) -> List[np.ndarray]:
    if img is None or img.size == 0:
        return []
        
    H, W = img.shape[:2]
    crops = []
    
    cx = (bbox.x1 + bbox.x2) / 2.0
    cy = (bbox.y1 + bbox.y2) / 2.0
    w = bbox.x2 - bbox.x1
    h = bbox.y2 - bbox.y1
    
    for factor in factors:
        sw = w * factor
        sh = h * factor
        
        x1 = int(max(0, cx - sw / 2.0))
        y1 = int(max(0, cy - sh / 2.0))
        x2 = int(min(W, cx + sw / 2.0))
        y2 = int(min(H, cy + sh / 2.0))
        
        # Guard against empty crops
        if (x2 - x1) < 4 or (y2 - y1) < 4:
            crop = img[int(bbox.y1):int(bbox.y2), int(bbox.x1):int(bbox.x2)]
        else:
            crop = img[y1:y2, x1:x2]
            
        if crop.size > 0:
            crops.append(crop)
            
    # Fallback to single crop if all scale crops failed
    if not crops:
        crop = img[int(bbox.y1):int(bbox.y2), int(bbox.x1):int(bbox.x2)]
        if crop.size > 0:
            crops.append(crop)
            
    return crops
