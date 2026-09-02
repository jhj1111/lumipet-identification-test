import numpy as np
import pytest

from lumipet.core import metrics
from lumipet.core.quality import QualityMetrics, RegistrationQualityInspector, StatusLevel


def _unit(idx, dim=16, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    v = np.zeros(dim, dtype=np.float32)
    v[idx % dim] = 1.0
    if jitter:
        v = v + rng.normal(0, jitter, dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _cluster(idx, n, jitter=0.0, dim=16, seed=0):
    return np.stack([_unit(idx, dim, jitter, seed + i) for i in range(n)])


def _qualities(n, score=80.0, conf=0.9):
    return [QualityMetrics(50.0, 300, 300, 1.0, conf, True, score) for _ in range(n)]


# ---------------------------------------------------------------- metrics


def test_identity_separation_perfect():
    mine = _cluster(0, 4)
    others = np.vstack([_cluster(1, 3), _cluster(2, 3)])
    s = metrics.identity_separation(mine, others)
    assert s["intra_mean"] == pytest.approx(1.0, abs=1e-5)
    assert s["inter_mean"] == pytest.approx(0.0, abs=1e-5)
    assert s["separation"] == pytest.approx(1.0, abs=1e-5)


def test_identity_separation_without_others():
    """비교 대상이 없으면 inter 를 0으로 두고 intra 를 그대로 쓴다."""
    s = metrics.identity_separation(_cluster(0, 4, jitter=0.3, seed=1), None)
    assert s["inter_mean"] == 0.0
    assert s["separation"] == pytest.approx(s["intra_mean"])


def test_identity_separation_confused_identity():
    """다른 개체와 구분되지 않으면 분리도가 0 근처로 떨어진다."""
    mine = _cluster(0, 4, jitter=0.9, seed=2)
    others = _cluster(0, 6, jitter=0.9, seed=50)     # 같은 방향 = 구분 불가
    s = metrics.identity_separation(mine, others)
    assert abs(s["separation"]) < 0.15


def test_identity_separation_single_embedding():
    s = metrics.identity_separation(_cluster(0, 1), _cluster(1, 3))
    assert s["intra_mean"] == 0.0


# ---------------------------------------------------------------- scoring


def _inspector():
    return RegistrationQualityInspector(min_blur=30.0, min_size=64, min_conf=0.60)


def test_consistency_full_marks_when_well_separated():
    mine = _cluster(0, 5, jitter=0.2, seed=3)
    others = np.vstack([_cluster(1, 4, jitter=0.2, seed=10),
                        _cluster(2, 4, jitter=0.2, seed=20)])
    rep = _inspector().evaluate_identity(mine, [1.0] * 5, _qualities(5), "cat",
                                         other_embeddings=others)
    assert rep.consistency_score == 25.0


def test_consistency_zero_when_indistinguishable():
    """다른 개체와 섞이면 0점과 오라벨링 경고가 나와야 한다."""
    mine = _cluster(0, 5, jitter=0.9, seed=4)
    others = _cluster(0, 8, jitter=0.9, seed=60)
    rep = _inspector().evaluate_identity(mine, [1.0] * 5, _qualities(5), "cat",
                                         other_embeddings=others)
    assert rep.consistency_score == 0.0
    assert any("오라벨" in r for r in rep.recommendations)


def test_consistency_is_not_judged_by_absolute_similarity():
    """intra 가 0.50 미만이어도 다른 개체와 잘 구분되면 감점되지 않아야 한다.

    ArcFace 는 절대 유사도가 아니라 각도 마진을 최적화한다. 학습이 진행되면
    inter 가 0 으로 밀리면서 intra 절대값도 함께 낮아질 수 있다.
    """
    rng = np.random.default_rng(7)
    mine = rng.normal(size=(5, 64)).astype(np.float32) * 0.25
    mine[:, 0] += 1.2                                    # 느슨하게 뭉친 군집
    mine /= np.linalg.norm(mine, axis=1, keepdims=True)
    others = rng.normal(size=(12, 64)).astype(np.float32)
    others /= np.linalg.norm(others, axis=1, keepdims=True)

    s = metrics.identity_separation(mine, others)
    assert s["intra_mean"] < 0.50                        # 현행 기준이면 0점
    assert s["separation"] > 0.25                        # 그러나 잘 분리되어 있다

    rep = _inspector().evaluate_identity(mine, [1.0] * 5, _qualities(5), "cat",
                                         other_embeddings=others)
    assert rep.consistency_score == 25.0
    assert rep.status_level != StatusLevel.POOR


def test_consistency_without_others_still_scores():
    """첫 등록이라 비교 대상이 없어도 평가가 가능해야 한다."""
    mine = _cluster(0, 4, jitter=0.2, seed=5)
    rep = _inspector().evaluate_identity(mine, [1.0] * 4, _qualities(4), "cat",
                                         other_embeddings=None)
    assert rep.consistency_score > 0.0
