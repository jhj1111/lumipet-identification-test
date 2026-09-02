import numpy as np
import pytest

from lumipet.core.config import Config
from lumipet.models.extractor.val import ExtractorValidator


class _StubExtractor:
    """크롭의 평균 색을 임베딩으로 쓴다. 더미 데이터셋은 개체마다 색이 달라 개체별로 뭉친다."""

    def predict_batch(self, crops):
        return np.asarray([c.mean(axis=(0, 1)) for c in crops], dtype=np.float32)


class _StubPipeline:
    def __init__(self):
        self.extractor = _StubExtractor()

    @property
    def detector(self):
        raise AssertionError("val 은 검출기를 쓰지 않는다")


def _cfg(dataset, **over):
    cfg = Config()
    cfg.dataset_path = str(dataset)
    cfg.min_images_per_id = 4
    cfg.batch_size = 8
    cfg.val_bootstrap = 0
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def test_val_reports_openset_metrics(dummy_dataset):
    result = ExtractorValidator(_cfg(dummy_dataset)).validate(pipeline=_StubPipeline())

    assert result["n_ids"] == 10
    assert result["n_known"] + result["n_unknown"] == 10
    assert result["n_unknown"] > 0                      # 미등록 개체가 있어야 FAR 을 잰다
    for key in ("map", "rank1", "rank5", "auc", "eer"):
        assert 0.0 <= result[key] <= 1.0
    assert "tar_at_far1" in result and "thr_far1" in result


def test_val_does_not_run_the_detector(dummy_dataset):
    # _StubPipeline.detector 는 접근만 해도 예외를 던진다
    ExtractorValidator(_cfg(dummy_dataset)).validate(pipeline=_StubPipeline())


def test_val_requires_a_pipeline(dummy_dataset):
    with pytest.raises(ValueError, match="pipeline"):
        ExtractorValidator(_cfg(dummy_dataset)).validate(pipeline=None)


def test_val_rejects_an_empty_dataset_path(tmp_path):
    cfg = _cfg(tmp_path / "does-not-exist")
    with pytest.raises(ValueError, match="dataset_path"):
        ExtractorValidator(cfg).validate(pipeline=_StubPipeline())


def test_val_bootstrap_brackets_the_point_estimate(dummy_dataset):
    result = ExtractorValidator(_cfg(dummy_dataset, val_bootstrap=50)).validate(pipeline=_StubPipeline())

    for key in ("map", "rank1", "tar_at_far1"):
        lo, hi = result[f"{key}_ci"]
        assert lo <= hi
        assert lo - 1e-9 <= result[key] <= hi + 1e-9


def test_val_scoring_matches_the_metrics_module(dummy_dataset):
    """부트스트랩용 빠른 경로가 lumipet.core.metrics 정의와 어긋나면 안 된다."""
    from lumipet.core import metrics
    from lumipet.models.extractor.val import _score

    v = ExtractorValidator(_cfg(dummy_dataset))
    result = v.validate(pipeline=_StubPipeline())
    sim, q_lab, q_unk, g_lab = v._last_scores

    fast = _score(sim, q_lab, q_unk, g_lab, np.arange(len(q_lab)), far=0.01)
    assert fast["map"] == pytest.approx(result["map"], abs=1e-9)
    assert fast["rank1"] == pytest.approx(result["rank1"], abs=1e-9)
    assert fast["tar"] == pytest.approx(result["tar_at_far1"], abs=1e-9)
    assert result["map"] == pytest.approx(
        metrics.mean_average_precision(v._last_q[~q_unk], q_lab[~q_unk], v._last_g, g_lab), abs=1e-9)
