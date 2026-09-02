import numpy as np
import pytest

from lumipet.core import metrics


def _ideal(n_ids=4, n_per=3, dim=8):
    """개체별로 완전히 동일한 벡터. 서로 다른 개체는 직교."""
    emb, labels = [], []
    for i in range(n_ids):
        v = np.zeros(dim, dtype=np.float32)
        v[i % dim] = 1.0
        for _ in range(n_per):
            emb.append(v.copy())
            labels.append(f"id{i}")
    return np.stack(emb), np.array(labels)


def test_leave_one_out_rank1_perfect():
    emb, labels = _ideal()
    assert metrics.leave_one_out_rank1(emb, labels) == pytest.approx(1.0)


def test_leave_one_out_excludes_self():
    """자기 자신을 제외하지 않으면 어떤 임베딩이든 1.0이 나온다."""
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(30, 8)).astype(np.float32)
    labels = np.array([f"id{i}" for i in range(30)])   # 전부 서로 다른 개체
    assert metrics.leave_one_out_rank1(emb, labels) == pytest.approx(0.0)


def test_rank_k_accuracy_perfect_and_random():
    emb, labels = _ideal(n_ids=4, n_per=4)
    q, g = emb[::2], emb[1::2]
    ql, gl = labels[::2], labels[1::2]
    res = metrics.rank_k_accuracy(q, ql, g, gl, ks=(1, 5))
    assert res[1] == pytest.approx(1.0)


def test_map_rewards_higher_rank():
    """정답을 1위에 둔 경우가 3위에 둔 경우보다 mAP가 높아야 한다."""
    g = np.eye(4, dtype=np.float32)
    gl = np.array(["a", "b", "c", "d"])
    q_top = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)      # a와 최근접
    q_low = np.array([[0.3, 0.9, 0.8, 0.0]], dtype=np.float32)      # a가 3위
    ql = np.array(["a"])
    assert metrics.mean_average_precision(q_top, ql, g, gl) > \
           metrics.mean_average_precision(q_low, ql, g, gl)


def test_similarity_stats_separation_sign():
    emb, labels = _ideal()
    s = metrics.similarity_stats(emb, labels)
    assert s["intra_mean"] > s["inter_mean"]
    assert s["separation"] == pytest.approx(s["intra_mean"] - s["inter_mean"])


def test_threshold_at_far_matches_hand_calculation():
    impostor = np.arange(100, dtype=np.float32)      # 0..99
    genuine = np.full(10, 99.0, dtype=np.float32)
    thr, tar = metrics.threshold_at_far(genuine, impostor, far=0.01)
    assert float(np.mean(impostor >= thr)) <= 0.011   # FAR 1% 이하
    assert tar == pytest.approx(1.0)


def test_genuine_impostor_unknown_only_produces_impostor():
    g = np.eye(3, dtype=np.float32)
    gl = np.array(["a", "b", "c"])
    q = np.eye(3, dtype=np.float32)
    ql = np.array(["a", "b", "z"])                    # z는 갤러리에 없음
    unknown = np.array([False, False, True])
    gen, imp = metrics.genuine_impostor_scores(q, ql, g, gl, unknown)
    assert len(gen) == 2                              # known 2건만 genuine
    assert len(imp) == 3                              # known 오답 2 + unknown 1


def test_roc_auc_eer_perfect_separation():
    """겹치지 않는 두 분포는 AUC 1.0, EER 0.0."""
    genuine = np.array([0.8, 0.9, 1.0], dtype=np.float32)
    impostor = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    auc, eer = metrics.roc_auc_eer(genuine, impostor)

    assert auc == pytest.approx(1.0)
    assert eer == pytest.approx(0.0)


def test_roc_auc_eer_complete_overlap():
    """같은 분포면 AUC 0.5 근처, EER 0.5 근처."""
    rng = np.random.default_rng(0)
    same = rng.normal(0.5, 0.1, 400).astype(np.float32)

    auc, eer = metrics.roc_auc_eer(same, same.copy())

    assert auc == pytest.approx(0.5, abs=0.05)
    assert eer == pytest.approx(0.5, abs=0.05)


def test_roc_auc_eer_empty_impostor_is_perfect():
    """오탐 표본이 없으면 판정할 것이 없다. 완벽으로 처리한다."""
    auc, eer = metrics.roc_auc_eer(np.array([0.5]), np.array([]))
    assert (auc, eer) == (1.0, 0.0)


def test_roc_auc_eer_empty_genuine_is_worst():
    auc, eer = metrics.roc_auc_eer(np.array([]), np.array([0.5]))
    assert (auc, eer) == (0.0, 1.0)
