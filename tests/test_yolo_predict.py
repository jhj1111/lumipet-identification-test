import pytest
import numpy as np
from unittest.mock import MagicMock
from lumipet.core.config import Config
from lumipet.models.yolo.detect.predict import YoloPredictor

def test_yolo_predictor_config_init():
    cfg = Config(yolo_fp16=True, use_onnx=False)
    predictor = YoloPredictor(config=cfg)
    assert getattr(predictor.cfg, "yolo_fp16", False) is True
    assert getattr(predictor.cfg, "use_onnx", False) is False

def test_yolo_predictor_postprocess():
    predictor = YoloPredictor(config=Config())

    # Mock Ultralytics Box
    mock_box = MagicMock()
    mock_box.cls = np.array([15.0])
    mock_box.xyxy = [np.array([10.0, 20.0, 100.0, 200.0])]
    mock_box.conf = np.array([0.95])
    mock_box.id = np.array([42])

    mock_ultra_res = MagicMock()
    mock_ultra_res.orig_img = np.zeros((480, 640, 3), dtype=np.uint8)
    mock_ultra_res.path = "test.jpg"
    mock_ultra_res.boxes = [mock_box]

    results = predictor.postprocess([mock_ultra_res], img=None, orig_img=None)
    assert len(results.boxes) == 1
    box = results.boxes[0]
    assert box.x1 == 10.0
    assert box.y1 == 20.0
    assert box.x2 == 100.0
    assert box.y2 == 200.0
    assert box.conf == 0.95
    assert box.cls == 15
    assert box.track_id == 42
