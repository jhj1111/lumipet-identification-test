from typing import Any, List, Optional
from lumipet.engine.predictor import BasePredictor
from lumipet.core.types import Results, BBox
from lumipet.utils import get_cfg_path

class YoloPredictor(BasePredictor):
    """
    YOLOv8 Predictor following the BasePredictor interface with FP16 and ONNX support.
    """
    _tracking_registered = False

    def preprocess(self, im: Any) -> Any:
        return im

    def inference(self, im: Any) -> Any:
        device = getattr(self, "device", "cpu")
        use_fp16 = getattr(self.cfg, "yolo_fp16", False) or getattr(self.cfg, "fp16", False)
        half = 'fp16' if use_fp16 and ("cuda" in str(device)) else 'fp32'

        if not self.streaming:
            # ultralytics 는 추적 콜백을 모델 객체에 등록하고, 이후 새로 만드는
            # predictor 에도 그대로 넘긴다(engine/model.py). 그래서 track() 을 한 번
            # 호출한 프로세스는 평범한 predict() 도 추적을 태운다. 모드가 바뀔 때
            # 콜백을 걷어내야 등록이 검출 박스를 그대로 받는다.
            if self._tracking_registered:
                self.model.reset_callbacks()
                self._tracking_registered = False
            return self.model(im, conf=self.cfg.conf, iou=self.cfg.iou, device=device, quantize=half, verbose=False)

        tracker = get_cfg_path(self.cfg.tracker)
        self.cfg.tracker = str(tracker) if tracker else "bytetrack.yaml"
        self._tracking_registered = True
        return self.model.track(
            im,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            persist=True,
            tracker=self.cfg.tracker,
            device=device,
            quantize=half,
            verbose=False
        )

    def postprocess(self, preds: Any, img: Any, orig_img: Any, target_id: Optional[List[int]] = None) -> Results:
        """Convert ultralytics Results object to custom Results representation."""
        target_ids = [15] if target_id is None else target_id
        ultra_res = preds[0]
        results = Results(orig_img=ultra_res.orig_img, path=ultra_res.path)

        # Optimize CPU transfers by copying all boxes to CPU at once
        cpu_boxes = ultra_res.boxes.cpu() if hasattr(ultra_res.boxes, 'cpu') else ultra_res.boxes

        for box in cpu_boxes:
            cls_val = int(box.cls[0].item()) if hasattr(box.cls[0], 'item') else int(box.cls[0])
            if target_ids is not None and cls_val not in target_ids:
                continue

            b = box.xyxy[0].numpy() if hasattr(box.xyxy[0], 'numpy') else box.xyxy[0]
            
            track_id = None
            if box.id is not None:
                try:
                    val = box.id
                    if hasattr(val, '__getitem__'):
                        val = val[0]
                    if hasattr(val, 'item') and callable(val.item):
                        val = val.item()
                    track_id = int(val)
                except Exception:
                    track_id = None

            conf_val = float(box.conf[0].item()) if hasattr(box.conf[0], 'item') else float(box.conf[0])

            bbox = BBox(
                x1=float(b[0]), y1=float(b[1]),
                x2=float(b[2]), y2=float(b[3]),
                conf=conf_val,
                cls=cls_val,
                track_id=track_id
            )
            results.boxes.append(bbox)

        return results
