"""추적 모드는 설정이 아니라 소스 종류로 결정된다.

영상·웹캠은 추적을 쓰고, 단일 이미지와 픽셀 배열(등록·이미지 분석)은 순수 검출을 쓴다.
등록이 추적기를 거치면 서로 무관한 사진들이 하나의 시퀀스처럼 칼만 평활화를 받아
크롭 좌표가 직전 사진 쪽으로 끌려간다.
"""
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from lumipet.core.config import Config
from lumipet.engine.predictor import BasePredictor
from lumipet.models.yolo.detect.predict import YoloPredictor


def _yolo_predictor(streaming: bool) -> YoloPredictor:
    predictor = YoloPredictor(config=Config(device="cpu"))
    predictor.model = MagicMock()
    predictor.streaming = streaming
    return predictor


def test_still_source_uses_plain_detection():
    """streaming=False 이면 model.track 이 아니라 model 이 호출되어야 한다."""
    predictor = _yolo_predictor(streaming=False)
    im = np.zeros((64, 64, 3), dtype=np.uint8)

    predictor.inference(im)

    predictor.model.assert_called_once()
    predictor.model.track.assert_not_called()


def test_stream_source_uses_tracking():
    """streaming=True 이면 model.track 이 persist=True 로 호출되어야 한다."""
    predictor = _yolo_predictor(streaming=True)
    im = np.zeros((64, 64, 3), dtype=np.uint8)

    predictor.inference(im)

    predictor.model.track.assert_called_once()
    assert predictor.model.track.call_args.kwargs["persist"] is True


def test_streaming_defaults_to_false():
    """플래그를 세팅하지 않은 예측기는 추적하지 않는다 (등록 경로의 안전한 기본값)."""
    predictor = YoloPredictor(config=Config(device="cpu"))
    predictor.model = MagicMock()

    predictor.inference(np.zeros((64, 64, 3), dtype=np.uint8))

    predictor.model.assert_called_once()
    predictor.model.track.assert_not_called()


class _StubPredictor(BasePredictor):
    """predict() 의 소스 분기만 확인하기 위한 최소 구현."""

    def preprocess(self, im):
        return im

    def inference(self, im):
        return object()

    def postprocess(self, preds, img, orig_img):
        return preds


def _stub(tmp_path) -> _StubPredictor:
    cfg = Config(device="cpu", show=False, save=False, dev=False)
    p = _StubPredictor(cfg)
    p.seen_streaming = []
    original = p.predict_once
    p.predict_once = lambda im: (p.seen_streaming.append(p.streaming), original(im))[1]
    return p


def test_pixel_array_source_is_not_streaming(tmp_path):
    """등록 경로는 ndarray 를 넘긴다. 추적이 켜지면 안 된다."""
    p = _stub(tmp_path)
    p.predict(np.zeros((64, 64, 3), dtype=np.uint8))
    assert p.seen_streaming == [False]


def test_image_file_source_is_not_streaming(tmp_path):
    img_path = tmp_path / "cat.png"
    cv2.imwrite(str(img_path), np.zeros((64, 64, 3), dtype=np.uint8))

    p = _stub(tmp_path)
    p.predict(str(img_path))
    assert p.seen_streaming == [False]


def test_video_source_is_streaming(tmp_path):
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    for _ in range(5):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    if not video_path.exists() or video_path.stat().st_size == 0:
        pytest.skip("이 환경의 OpenCV 빌드가 mp4 쓰기를 지원하지 않는다")

    p = _stub(tmp_path)
    p.predict(str(video_path))
    assert p.seen_streaming, "프레임이 한 장도 처리되지 않았다"
    assert all(p.seen_streaming), "영상 소스는 모든 프레임에서 streaming 이어야 한다"


def test_track_option_removed_from_config():
    """추적 여부는 더 이상 설정값이 아니다."""
    assert not hasattr(Config(), "track")

    default_yaml = Path(__file__).parent.parent / "lumipet" / "cfg" / "default.yaml"
    assert "\ntrack:" not in default_yaml.read_text()


def test_tracker_option_is_kept():
    """어떤 추적기를 쓸지는 여전히 설정으로 고른다."""
    assert Config().tracker == "cfg/trackers/fasttrack.yaml"


class _RecordingDetector:
    """파이프라인이 검출기를 어떻게 호출하는지 기록하는 스텁."""

    def __init__(self):
        self.calls = []

    def predict(self, source, **kwargs):
        from lumipet.core.types import Results
        self.calls.append(kwargs)
        return Results(orig_img=np.zeros((64, 64, 3), dtype=np.uint8), path="frame", boxes=[])


def _reid_predictor(detector):
    from unittest.mock import MagicMock
    from lumipet.core.config import Config
    from lumipet.models.reid.predict import ReIdPredictor

    cfg = Config(device="cpu", show=False, save=False, dev=False, imgsz=32)
    extractor = MagicMock()
    extractor.cfg = cfg
    extractor.predict.return_value = np.zeros(8, dtype=np.float32)
    extractor.store.get_all.return_value = (np.zeros((0, 8), dtype=np.float32), [])
    return ReIdPredictor(detector=detector, extractor=extractor, matcher=MagicMock(), config=cfg)


def test_predict_accepts_explicit_streaming_override():
    """상위 파이프라인이 프레임을 넘길 때는 소스 종류가 아니라 지시를 따라야 한다."""
    cfg = Config(device="cpu", show=False, save=False, dev=False)
    p = _StubPredictor(cfg)
    p.predict(np.zeros((64, 64, 3), dtype=np.uint8), streaming=True)
    assert p.streaming is True

    p.predict(np.zeros((64, 64, 3), dtype=np.uint8), streaming=False)
    assert p.streaming is False


def test_pipeline_propagates_streaming_to_detector():
    """영상 루프 안에서는 검출기도 추적 모드여야 한다.

    ReIdPredictor 는 프레임마다 detector.predict(ndarray) 를 부른다. 검출기가
    자기 소스만 보고 판단하면 영상인데도 매번 순수 검출로 떨어진다.
    """
    detector = _RecordingDetector()
    pipeline = _reid_predictor(detector)

    pipeline.streaming = True
    pipeline.predict_once(np.zeros((64, 64, 3), dtype=np.uint8))

    assert detector.calls, "검출기가 호출되지 않았다"
    assert detector.calls[-1].get("streaming") is True, (
        f"영상 루프인데 검출기에 streaming 이 전달되지 않았다: {detector.calls[-1]}"
    )


def test_pipeline_propagates_still_mode_to_detector():
    """등록·이미지 분석 경로에서는 검출기도 순수 검출이어야 한다."""
    detector = _RecordingDetector()
    pipeline = _reid_predictor(detector)

    pipeline.predict(np.zeros((64, 64, 3), dtype=np.uint8))

    assert detector.calls[-1].get("streaming") is False


# --- predict 콜백 · 저장 경로 전달과 트랙 상태 노출 ---------------------------

def test_base_model_forwards_kwargs():
    from lumipet.engine.model import BaseModel

    seen = {}

    class _Pred:
        def __call__(self, source, streaming=None, save_path=None, on_frame=None):
            seen.update(source=source, streaming=streaming, save_path=save_path, on_frame=on_frame)

    class _Model(BaseModel):
        def _load_model(self, weights):
            pass

        def _get_predictor(self):
            return _Pred()

    def cb(idx, total, res):
        pass

    _Model(cfg=Config(device="cpu")).predict("v.mp4", streaming=True, save_path="o.mp4", on_frame=cb)
    assert seen == {"source": "v.mp4", "streaming": True, "save_path": "o.mp4", "on_frame": cb}


def test_base_predictor_call_forwards_save_path_and_on_frame(tmp_path):
    cfg = Config(device="cpu", show=False, save=False, dev=False)
    p = _StubPredictor(cfg)
    frames = []
    out = tmp_path / "o.png"
    p(np.zeros((64, 64, 3), dtype=np.uint8), save_path=str(out), on_frame=lambda i, n, r: frames.append(i))
    assert frames == [1]


class _TrackedDetector:
    """트랙 1개짜리 박스를 매 프레임 돌려주는 스텁. 크롭이 품질 필터를 통과하도록 노이즈 영상."""

    def __init__(self):
        rng = np.random.default_rng(0)
        self.img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)

    def predict(self, source, **kwargs):
        from lumipet.core.types import BBox, Results
        return Results(orig_img=self.img, path="frame",
                       boxes=[BBox(0, 0, 48, 48, conf=0.9, cls=0, track_id=1)])


def test_results_carry_track_state_and_matched_now():
    from lumipet.core.types import MatchResult

    pipeline = _reid_predictor(_TrackedDetector())
    pipeline.extractor.predict_batch.side_effect = lambda crops: np.ones((len(crops), 8), dtype=np.float32)
    pipeline.matcher.match.return_value = MatchResult(cat_id="Nabi", similarity=0.9, is_known=True)
    pipeline.streaming = True

    first = pipeline.predict_once(np.zeros((64, 64, 3), dtype=np.uint8))
    second = pipeline.predict_once(np.zeros((64, 64, 3), dtype=np.uint8))

    assert first.matched_now == [True]
    assert first.track_states[0] in {"Unknown", "Candidate", "Locked"}
    assert second.matched_now == [False]
    assert second.track_states == [first.track_states[0]]


def test_results_defaults_empty():
    from lumipet.core.types import Results
    res = Results(orig_img=np.zeros((4, 4, 3), dtype=np.uint8), path="")
    assert res.track_states == []
    assert res.matched_now == []


def _write_video(path, frames=3, size=(32, 32)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for _ in range(frames):
        w.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    w.release()


def test_video_fourcc_setting_overrides_extension_default(tmp_path, monkeypatch):
    """결과 영상 코덱은 설정으로 바꿀 수 있어야 한다 (mp4 → 기본 mp4v)."""
    import lumipet.engine.predictor as pred_mod

    used = []
    real = cv2.VideoWriter_fourcc
    monkeypatch.setattr(pred_mod.cv2, "VideoWriter_fourcc", lambda *c: (used.append("".join(c)), real(*c))[1])

    src = tmp_path / "in.mp4"
    _write_video(src)

    cfg = Config(device="cpu", show=False, save=False, dev=False, video_fourcc="MJPG")
    _StubPredictor(cfg).predict(str(src), save_path=str(tmp_path / "out.mp4"))
    assert used[-1] == "MJPG"

    used.clear()
    cfg = Config(device="cpu", show=False, save=False, dev=False)
    _StubPredictor(cfg).predict(str(src), save_path=str(tmp_path / "out2.mp4"))
    assert used[-1] == "mp4v"
