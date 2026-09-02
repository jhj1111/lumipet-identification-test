import os
import cv2
import numpy as np
import pytest
from pathlib import Path
from lumipet.models.extractor.model import ExtractorModel
from lumipet.models.extractor.embedding import EmbeddingStore
from lumipet.core.config import get_config

class DummyDetectorBox:
    def __init__(self, x1, y1, x2, y2, conf=0.9):
        self.xyxy = [x1, y1, x2, y2]
        self.conf = conf
        self.track_id = 1
    def crop(self, img):
        return img[int(self.y1):int(self.y2), int(self.x1):int(self.x2)]
    @property
    def x1(self): return self.xyxy[0]
    @property
    def y1(self): return self.xyxy[1]
    @property
    def x2(self): return self.xyxy[2]
    @property
    def y2(self): return self.xyxy[3]

class DummyDetectorResults:
    def __init__(self, img, boxes):
        self.orig_img = img
        self.boxes = boxes

class DummyDetector:
    def __init__(self, boxes=None):
        self._boxes = boxes
    def predict(self, im):
        if isinstance(im, (str, Path)):
            im = cv2.imread(str(im))
        h, w = im.shape[:2]
        boxes = self._boxes if self._boxes is not None else [DummyDetectorBox(10, 10, w - 10, h - 10, conf=0.92)]
        return DummyDetectorResults(im, boxes)

def test_register_strict_filtering_and_profile_creation(tmp_path, monkeypatch):
    # Setup test dataset directory with 1 sharp and 1 blurry image
    cat_dir = tmp_path / "dataset" / "Nabi"
    cat_dir.mkdir(parents=True)
    
    # Sharp image
    np.random.seed(42)
    sharp_img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    cv2.imwrite(str(cat_dir / "sharp.jpg"), sharp_img)
    
    # Blurry/solid image (should be rejected by Strict Gate)
    blur_img = np.full((200, 200, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(cat_dir / "blur.jpg"), blur_img)
    
    db_path = str(tmp_path / "test.db")
    cfg = get_config()
    cfg.db_path = db_path
    cfg.reg_blur_threshold = 30.0
    cfg.reg_min_crop_size = 64
    cfg.reg_min_det_conf = 0.60
    
    # Mock extractor predictor
    class DummyExtractor(ExtractorModel):
        def _load_model(self, path): self.model = None
        def _get_trainer(self): pass
        def _get_validator(self): pass
        def _get_predictor(self):
            class Pred:
                def predict_batch(self, paths):
                    return np.random.randn(len(paths), 128).astype(np.float32)
            return Pred()
            
    extractor = DummyExtractor(db_path=db_path, cfg=cfg)
    extractor.detector = DummyDetector()
    
    # Run register
    extractor.register(source=str(tmp_path / "dataset"), label="Nabi")
    
    # Verify only sharp.jpg registered in DB
    cursor = extractor.store.conn.cursor()
    cursor.execute("SELECT image_path, quality_score FROM embeddings WHERE label = 'Nabi'")
    rows = cursor.fetchall()
    assert len(rows) == 1
    assert "sharp.jpg" in rows[0][0]
    
    # Verify identity_profiles created
    prof = extractor.store.get_identity_profile("Nabi")
    assert prof is not None
    assert prof.sample_count == 1
    assert prof.status_level.value != "UNCHECKED"
    extractor.store.close()
