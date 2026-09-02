"""개체별 매칭 임계값.

전역 임계값 하나로는 개체마다 다른 점수 스케일을 감당하지 못한다. 배포 영상 측정에서
전역 0.433 은 lulu 를 한 프레임도 수락하지 못했고(TAR 0%), 전역 0.20 은 white 에서
미등록 개체를 97% 수락했다. 개체마다 갤러리 통계로 임계값을 잡으면 둘 다 해결된다.

임계값 추정식은 impostor 와 genuine 사이의 볼록 결합이다.
    threshold = inter + ratio x (intra - inter)
ratio 기본값 0.8 은 개체 2마리로 잡은 잠정치다(dev/notes/2026-08-22-similarity-diagnosis.md).
"""
import numpy as np
import pytest

from lumipet.core.config import Config
from lumipet.core.quality import (QualityMetrics, RegistrationQualityInspector,
                               StatusLevel, SuitabilityReport)
from lumipet.models.extractor.embedding import EmbeddingStore
from lumipet.models.matcher.faiss import FaissMatcher
from lumipet.models.matcher.knn import KnnMatcher


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_config_exposes_identity_threshold_ratio():
    assert Config().identity_threshold_ratio == 0.8


def _build(matcher_cls, threshold):
    """KnnMatcher 는 cfg 를 받지 않는다. 매처별 생성 방식만 흡수한다."""
    if matcher_cls is FaissMatcher:
        return matcher_cls(threshold=threshold, cfg=Config(k=1, threshold=threshold))
    return matcher_cls(k=1, threshold=threshold)


@pytest.mark.parametrize("matcher_cls", [FaissMatcher, KnnMatcher])
def test_per_identity_threshold_overrides_global(matcher_cls):
    """개체별 임계값이 있으면 전역 임계값 대신 그것으로 수락 여부를 정한다."""
    matcher = _build(matcher_cls, 0.9)
    embeddings = np.stack([_unit([1, 0, 0]), _unit([0, 1, 0])])
    matcher.fit(embeddings, ["white", "lulu"])

    # 전역 0.9 만 있으면 유사도 1.0 인 정확 일치도 lulu 는 통과하지만 ...
    matcher.set_identity_thresholds({"lulu": 0.99, "white": 0.2})

    res_white = matcher.match(_unit([0.9, 0.1, 0.0]))
    assert res_white.cat_id == "white"
    assert bool(res_white.is_known), "white 임계값 0.2 를 넘었는데 Unknown 이 되었다"

    res_lulu = matcher.match(_unit([0.4, 0.9, 0.0]))  # lulu 와 cos 0.914
    assert res_lulu.similarity < 0.99
    assert not bool(res_lulu.is_known), "lulu 임계값 0.99 를 못 넘었는데 수락되었다"
    assert res_lulu.cat_id == "Unknown"


@pytest.mark.parametrize("matcher_cls", [FaissMatcher, KnnMatcher])
def test_missing_identity_threshold_falls_back_to_global(matcher_cls):
    matcher = _build(matcher_cls, 0.5)
    matcher.fit(np.stack([_unit([1, 0, 0])]), ["momo"])
    matcher.set_identity_thresholds({"lulu": 0.99})  # momo 는 없음

    res = matcher.match(_unit([1, 0, 0]))
    assert res.cat_id == "momo"
    assert bool(res.is_known)


def test_inspector_estimates_threshold_between_inter_and_intra():
    inspector = RegistrationQualityInspector(identity_threshold_ratio=0.8)
    # 서로 가까운 4장 + 멀리 있는 다른 개체 4장
    own = np.stack([_unit([1.0, 0.3 * i, 0.0]) for i in range(4)])
    others = np.stack([_unit([0.0, 0.2 * i, 1.0]) for i in range(4)])

    qualities = [
        QualityMetrics(blur_score=120.0, crop_w=400, crop_h=400, aspect_ratio=1.0,
                       det_conf=0.9, is_valid=True, quality_score=95.0)
        for _ in range(4)
    ]
    report = inspector.evaluate_identity(
        embeddings=own, aspect_ratios=[1.0, 1.1, 0.9, 1.0], qualities=qualities,
        label="lulu", other_embeddings=others,
    )

    from lumipet.core import metrics
    sep = metrics.identity_separation(own, others)
    expected = sep["inter_mean"] + 0.8 * sep["separation"]
    assert report.threshold == pytest.approx(expected, abs=1e-6)
    assert sep["inter_mean"] < report.threshold < sep["intra_mean"]


def test_store_round_trips_identity_threshold(tmp_path):
    store = EmbeddingStore(str(tmp_path / "db.db"))
    report = SuitabilityReport(
        label="lulu", sample_count=7, total_score=90.0, quality_avg=95.0,
        quality_score_weighted=28.5, detect_score=18.0, consistency_score=20.0,
        diversity_score=20.0, status_level=StatusLevel.EXCELLENT, recommendations=[],
        threshold=0.253,
    )
    store.save_identity_profile(report)

    assert store.get_identity_profile("lulu").threshold == pytest.approx(0.253)
    assert store.get_identity_thresholds() == {"lulu": pytest.approx(0.253)}
    store.close()


def test_store_threshold_absent_for_unchecked_label(tmp_path):
    store = EmbeddingStore(str(tmp_path / "db.db"))
    assert store.get_identity_profile("nobody").threshold is None
    assert store.get_identity_thresholds() == {}
    store.close()
