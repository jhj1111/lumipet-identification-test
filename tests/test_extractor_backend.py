import logging
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from lumipet.core.config import Config


TINY = "resnet18"   # timm 내장, 가볍다. HF 다운로드 없이 아키텍처만 만든다.


def _cfg(tmp_path, **kw):
    base = dict(model_name=TINY, imgsz=64, device="cpu", fp16=False,
                grad_checkpointing=False, db_path=str(tmp_path / "t.db"),
                verbose="ERROR")
    base.update(kw)
    return Config(**base)


def _build(cfg):
    from lumipet.models.extractor.mega_descriptor.model import MegaDesExtractorModel
    return MegaDesExtractorModel(cfg=cfg)


def test_backend_is_torch_for_pth(tmp_path):
    m = _build(_cfg(tmp_path, extractor_weights=str(tmp_path / "none.pth")))
    assert m.backend == "torch"
    assert m.model is not None
    assert m.session is None


def test_torch_uses_pretrained_without_checkpoint(tmp_path):
    """가중치가 없으면 사전학습 가중치가 출발점이므로 받아와야 한다."""
    import timm

    cfg = _cfg(tmp_path, extractor_weights=str(tmp_path / "absent.pth"))
    with patch("timm.create_model", wraps=timm.create_model) as spy:
        _build(cfg)
    assert spy.call_args.kwargs["pretrained"] is True


def test_torch_skips_pretrained_when_checkpoint_exists(tmp_path):
    """체크포인트로 덮어쓸 것이면 사전학습 가중치를 받아올 이유가 없다."""
    import timm

    ref = timm.create_model(TINY, pretrained=False, num_classes=0)
    ckpt = tmp_path / "w.pth"
    torch.save({"model": ref.state_dict()}, ckpt)

    cfg = _cfg(tmp_path, extractor_weights=str(ckpt))
    with patch("timm.create_model", wraps=timm.create_model) as spy:
        m = _build(cfg)
    assert spy.call_args.kwargs["pretrained"] is False
    # 체크포인트가 실제로 반영됐는지
    a = next(iter(m.model.state_dict().values()))
    b = next(iter(ref.state_dict().values()))
    assert torch.allclose(a, b)


def test_broken_checkpoint_raises(tmp_path):
    """로딩 실패 시 랜덤 가중치로 계속하지 않는다."""
    bad = tmp_path / "bad.pth"
    torch.save({"model": {"nonexistent.weight": torch.zeros(3)}}, bad)
    with pytest.raises(RuntimeError, match="Failed to load extractor weights"):
        _build(_cfg(tmp_path, extractor_weights=str(bad)))


def _make_onnx(path, dim=8, imgsz=32, meta=True, dynamic_out=False):
    """작은 ONNX 를 즉석에서 만든다. Swin-L export 는 26초라 재사용하지 않는다."""
    import onnx

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Linear(3 * imgsz * imgsz, dim)
        def forward(self, x):
            return self.f(x.flatten(1))

    axes = {"input": {0: "batch_size"}}
    axes["output"] = {0: "batch_size", 1: "d"} if dynamic_out else {0: "batch_size"}
    torch.onnx.export(Tiny().eval(), torch.randn(1, 3, imgsz, imgsz), str(path),
                      input_names=["input"], output_names=["output"], dynamic_axes=axes)
    if meta:
        m = onnx.load(str(path))
        while len(m.metadata_props):
            m.metadata_props.pop()
        for k, v in (("imgsz", str(imgsz)), ("model_name", "tiny"),
                     ("extractor_type", "probe"), ("threshold", "0.7")):
            mp = m.metadata_props.add(); mp.key = k; mp.value = v
        onnx.save(m, str(path))
    return path


def test_backend_is_onnx_for_onnx(tmp_path):
    p = _make_onnx(tmp_path / "m.onnx")
    m = _build(_cfg(tmp_path, extractor_weights=str(p)))
    assert m.backend == "onnx"
    assert m.session is not None
    assert m.model is None


def test_onnx_backend_reads_embedding_size(tmp_path):
    p = _make_onnx(tmp_path / "m.onnx", dim=8)
    assert _build(_cfg(tmp_path, extractor_weights=str(p))).embedding_size == 8


def test_onnx_backend_reads_imgsz_from_metadata(tmp_path):
    p = _make_onnx(tmp_path / "m.onnx", imgsz=32, meta=True)
    m = _build(_cfg(tmp_path, extractor_weights=str(p), imgsz=999))
    assert m.cfg.imgsz == 32


def test_onnx_backend_falls_back_to_input_shape_for_imgsz(tmp_path):
    p = _make_onnx(tmp_path / "m.onnx", imgsz=32, meta=False)
    m = _build(_cfg(tmp_path, extractor_weights=str(p), imgsz=999))
    assert m.cfg.imgsz == 32


def test_onnx_backend_infers_embedding_size_by_probe(tmp_path):
    """출력 차원이 동적이면 더미 추론으로 알아낸다."""
    p = _make_onnx(tmp_path / "m.onnx", dim=8, dynamic_out=True)
    assert _build(_cfg(tmp_path, extractor_weights=str(p))).embedding_size == 8


def test_missing_onnx_file_fails_loudly(tmp_path):
    """조용한 pretrained 폴백이 아니라 예외여야 한다."""
    with pytest.raises(RuntimeError, match="ONNX"):
        _build(_cfg(tmp_path, extractor_weights=str(tmp_path / "absent.onnx")))


def test_onnx_backend_raises_when_size_undeterminable(tmp_path):
    """정적 shape 도 더미 추론도 실패하면 예외다 (3단 폴백의 마지막).

    실제로 그런 ONNX 를 만들기는 어려우므로 세션을 가짜로 바꿔 폴백 사슬만 검사한다.
    """
    p = _make_onnx(tmp_path / "m.onnx", dim=8, dynamic_out=True)
    m = _build(_cfg(tmp_path, extractor_weights=str(p)))

    class _Broken:
        def get_outputs(self):
            return [type("O", (), {"shape": ["batch", "d"], "name": "output"})()]
        def get_inputs(self):
            return [type("I", (), {"shape": ["batch", 3, "h", "w"], "name": "input"})()]
        def run(self, *a, **k):
            raise RuntimeError("probe failed")

    m.session = _Broken()
    with pytest.raises(RuntimeError, match="embedding dimension"):
        m._onnx_embedding_size()


def test_predictor_receives_backend_and_session(tmp_path):
    p = _make_onnx(tmp_path / "m.onnx", dim=8, imgsz=32)
    m = _build(_cfg(tmp_path, extractor_weights=str(p)))
    pred = m._get_predictor()
    assert pred.backend == "onnx"
    assert pred.session is m.session


def test_onnx_predict_returns_normalized_embedding(tmp_path):
    p = _make_onnx(tmp_path / "m.onnx", dim=8, imgsz=32)
    m = _build(_cfg(tmp_path, extractor_weights=str(p)))
    emb = np.asarray(m.predict(np.zeros((40, 40, 3), dtype=np.uint8))).ravel()
    assert emb.shape == (8,)
    assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4


def test_empty_batch_uses_model_embedding_size(tmp_path):
    """빈 배치에서도 하드코딩 512 가 아니라 모델의 실제 차원을 쓴다."""
    p = _make_onnx(tmp_path / "m.onnx", dim=8, imgsz=32)
    m = _build(_cfg(tmp_path, extractor_weights=str(p)))
    assert m.predict_batch([]).shape == (0, 8)


def test_predictor_has_no_use_onnx_reference():
    """설정 플래그가 아니라 backend 로 분기해야 한다."""
    src = (Path(__file__).parent.parent / "lumipet" / "models" / "extractor" / "predict.py").read_text()
    assert "use_onnx" not in src


def test_train_rejects_onnx_backend(tmp_path):
    p = _make_onnx(tmp_path / "m.onnx")
    m = _build(_cfg(tmp_path, extractor_weights=str(p)))
    with pytest.raises(RuntimeError, match=r"\.pth"):
        m.train()


def test_export_rejects_onnx_backend(tmp_path):
    p = _make_onnx(tmp_path / "m.onnx")
    m = _build(_cfg(tmp_path, extractor_weights=str(p)))
    with pytest.raises(RuntimeError, match=r"\.pth"):
        m.export()


@contextmanager
def _capture_logger(level=logging.WARNING):
    """LOGGER.propagate 가 False 라 caplog 이 못 잡는다. 핸들러를 직접 단다."""
    from lumipet.utils.logger import LOGGER

    records = []

    class _Cap(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Cap()
    prev = LOGGER.level
    LOGGER.setLevel(level)
    LOGGER.addHandler(handler)
    try:
        yield records
    finally:
        LOGGER.removeHandler(handler)
        LOGGER.setLevel(prev)


def _force_cpu_only_session(monkeypatch):
    """GPU 유무와 무관하게 CPU 폴백 상황을 만든다."""
    import onnxruntime as ort

    real = ort.InferenceSession

    def cpu_only(path, *args, **kwargs):
        kwargs.pop("providers", None)
        return real(path, *args, providers=["CPUExecutionProvider"], **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", cpu_only)


def test_onnx_warns_when_cuda_falls_back_to_cpu(tmp_path, monkeypatch):
    """CUDA 를 요청했는데 CPU 로 떨어지면 조용히 느려진다. 경고해야 한다."""
    p = _make_onnx(tmp_path / "m.onnx")
    _force_cpu_only_session(monkeypatch)
    with _capture_logger() as records:
        _build(_cfg(tmp_path, extractor_weights=str(p), device="cuda"))
    warned = [r for r in records if r.levelno == logging.WARNING]
    assert len(warned) == 1
    assert "CPUExecutionProvider" in warned[0].getMessage()


def test_onnx_does_not_warn_when_cpu_requested(tmp_path):
    """CPU 를 요청해서 CPU 로 돈 것은 정상이다. 잡음을 내지 않는다."""
    p = _make_onnx(tmp_path / "m.onnx")
    with _capture_logger() as records:
        _build(_cfg(tmp_path, extractor_weights=str(p), device="cpu"))
    assert [r for r in records if r.levelno == logging.WARNING] == []
