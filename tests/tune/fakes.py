"""실행기 테스트용 가짜 ReID 파사드 — GPU · 모델 로딩 없음."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any


class FakeYolo:
    """ultralytics YOLO 대역: reset_callbacks 호출과 predictor 대입을 기록한다."""

    def __init__(self, log: list) -> None:
        self.log = log
        self.reset_calls = 0
        self._predictor: Any = "stale"

    def reset_callbacks(self) -> None:
        self.reset_calls += 1
        self.log.append("reset_callbacks")

    @property
    def predictor(self):
        return self._predictor

    @predictor.setter
    def predictor(self, value) -> None:
        self._predictor = value
        self.log.append(f"yolo.predictor={value!r}")


class FakeMatcher:
    def __init__(self, log: list) -> None:
        self.log = log
        self.thresholds: dict | None = None

    def set_identity_thresholds(self, th: dict) -> None:
        self.thresholds = th
        self.log.append("set_identity_thresholds")


class FakePipeline:
    def __init__(self, reid: "FakeReID") -> None:
        self.reid = reid
        self.predictor: Any = None

    def predict(self, source, save_path=None, on_frame=None, **_kw):
        reid = self.reid
        reid.log.append("predict")
        reid.seen.append({
            "source": source,
            "yolo_predictor": reid.detector.model._predictor,
            "pipeline_predictor": self.predictor,
            "cfg": dict(vars(reid.cfg)),
        })
        for idx, rows in enumerate(reid.rows_for(source), start=1):
            on_frame(idx, len(reid.rows_for(source)), rows)


class FakeBox:
    def __init__(self, track_id, conf=0.9) -> None:
        self.track_id = track_id
        self.x1, self.y1, self.x2, self.y2 = 0, 0, 10, 10
        self.conf = conf


class FakeResult:
    """FrameCollector 가 읽는 결과 대역. tracks = [(track_id, cat_id, is_known)]."""

    def __init__(self, tracks) -> None:
        self.boxes = [FakeBox(t) for t, _, _ in tracks]
        self.match_results = [
            SimpleNamespace(cat_id=c, similarity=0.9, is_known=k) for _, c, k in tracks
        ]
        self.track_states = ["tracked"] * len(tracks)
        self.matched_now = [True] * len(tracks)


class FakeReID:
    """frames[source] = 프레임별 [(track_id, cat_id, is_known)] 목록."""

    def __init__(self, frames: dict | None = None) -> None:
        self.log: list = []
        self.seen: list = []
        self.frames = frames or {}
        self.cfg = SimpleNamespace(
            conf=0.25, show=True, save=True, tracker="cfg/trackers/fasttrack.yaml",
            vote_window=5, model_name="m",
        )
        self.detector = SimpleNamespace(model=FakeYolo(self.log))
        self.matcher = FakeMatcher(self.log)
        self.extractor = SimpleNamespace(
            store=object(), quality_inspector=object(), cfg=SimpleNamespace(model_name="m")
        )
        self.pipeline = FakePipeline(self)

    def rows_for(self, source):
        return [FakeResult(f) if f else None for f in self.frames.get(str(source), [])]

    def predict(self, source=None, save_path=None, on_frame=None):
        return self.pipeline.predict(source=source, save_path=save_path, on_frame=on_frame)


class FakePredictor:
    """ReIdPredictor 대역: 생성 순서를 로그에 남긴다."""

    def __init__(self, detector, extractor, matcher, cfg) -> None:
        matcher.log.append("ReIdPredictor()")
        self.cfg = cfg

    def __repr__(self) -> str:
        return "FakePredictor"
