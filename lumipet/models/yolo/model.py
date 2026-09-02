from typing import Any, Optional, Union
from pathlib import Path
from ultralytics import YOLO
from lumipet.engine.model import BaseModel
from lumipet.models.yolo.detect.predict import YoloPredictor

class YoloModel(BaseModel):
    """
    YOLOv8 Detection Model Wrapper.
    """
    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = "yolov8n.pt",
        task: str = "detect",
        cfg: Optional[Any] = None,
    ):
        super().__init__(model_path, task, cfg=cfg)
        self._load_model(model_path)

    def _load_model(self, weights: str):
        self.model = YOLO(weights)

    def _get_predictor(self, **kwargs):
        # Determine path based on config acceleration settings
        model_path = self.model_path
        if getattr(self.cfg, "use_tensorrt", False):
            model_path = self.cfg.engine_detector
        elif getattr(self.cfg, "use_onnx", False):
            model_path = self.cfg.onnx_detector
            
        if model_path != self.model_path:
            # Re-load YOLO model with ONNX/TensorRT path
            self.model = YOLO(model_path)
            
        predictor = YoloPredictor(self.cfg)
        predictor.setup_model(self.model)
        return predictor
