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
        # 백엔드는 detector_weights 의 확장자가 정한다. YOLO(weights) 가
        # .pt / .onnx / .engine 를 자체 처리하므로 여기서 분기하지 않는다.
        predictor = YoloPredictor(self.cfg)
        predictor.setup_model(self.model)
        return predictor
