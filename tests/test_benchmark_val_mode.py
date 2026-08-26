"""reid val 은 학습 중 지표와 같은 모듈을 써야 정의가 어긋나지 않는다."""
import pytest

from reid.core.config import Config
from reid.models.extractor.val import ExtractorValidator


def test_validate_requires_benchmark_path():
    """경로 없이 부르면 조용히 0을 돌려주지 말고 멈춘다."""
    v = ExtractorValidator(Config(device="cpu", deploy_test_path=""))
    with pytest.raises(ValueError, match="deploy_test_path"):
        v.validate(pipeline=object())


def test_split_selects_path():
    cfg = Config(device="cpu", deploy_val_path="/a/val", deploy_test_path="/b/test")
    v = ExtractorValidator(cfg)
    assert v._split_path("test") == "/b/test"
    assert v._split_path("val") == "/a/val"


def test_latency_is_no_longer_reported():
    """PipelineProfiler 가 구간별로 더 정밀하게 재므로 중복이다."""
    import inspect
    src = inspect.getsource(ExtractorValidator)
    assert "latency" not in src
