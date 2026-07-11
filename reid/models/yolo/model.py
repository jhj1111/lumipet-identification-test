from typing import Any, Optional, Union
from pathlib import Path
from ultralytics import YOLO
from reid.engine.model import BaseModel
from reid.models.yolo.detect.predict import YoloPredictor

class YoloModel(BaseModel):
    """
    YOLOv8 Detection Model Wrapper.
    """
    def __init__(self, model_path: Optional[Union[str, Path]] = "yolov8n.pt", task: str = "detect"):
        super().__init__(model_path, task)
        self._load_model(model_path)

    def _load_model(self, weights: str):
        self.model = YOLO(weights)

    def _get_predictor(self, **kwargs):
        # Determine path based on config acceleration settings
        model_path = self.model_path
        if getattr(self.cfg, "use_tensorrt", False):
            model_path = getattr(self.cfg, "engine_detector_path", "weights/yolo26n.engine")
        elif getattr(self.cfg, "use_onnx", False):
            model_path = getattr(self.cfg, "onnx_detector_path", "weights/yolo26n.onnx")
            
        if model_path != self.model_path:
            # Re-load YOLO model with ONNX/TensorRT path
            self.model = YOLO(model_path)
            
        predictor = YoloPredictor(self.cfg)
        predictor.setup_model(self.model)
        return predictor
