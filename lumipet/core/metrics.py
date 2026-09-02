from typing import Dict, Iterable, Optional, Tuple

import numpy as np

# np.trapz 는 NumPy 2.0 에서 제거되고 trapezoid 로 바뀌었다. pyproject 가 numpy 를
# 버전 없이 고정하므로 어느 쪽 환경에서도 동작하게 둔다.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def _l2(emb: np.ndarray) -> np.ndarray:
    """L2 정규화. 정규화된 벡터의 내적이 곧 코사인 유사도가 된다."""
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim == 1:
        emb = emb.reshape(1, -1)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-12)


def leave_one_out_rank1(emb: np.ndarray, labels: Iterable) -> float:
    """자기 자신을 제외한 최근접 이웃의 라벨이 일치하는 비율.

    gallery/query 분할 없이 계산되므로 학습 중 closed-set 모니터링에 쓴다.
    """
    emb = _l2(emb)
    labels = np.asarray(labels)
    if len(labels) < 2:
        return 0.0

    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    nn = np.argmax(sim, axis=1)
    return float(np.mean(labels[nn] == labels))


def rank_k_accuracy(q_emb, q_labels, g_emb, g_labels,
                    ks: Tuple[int, ...] = (1, 5)) -> Dict[int, float]:
    """query 상위 k개 안에 정답 개체가 있는 비율."""
    q, g = _l2(q_emb), _l2(g_emb)
    q_labels, g_labels = np.asarray(q_labels), np.asarray(g_labels)
    if len(q_labels) == 0 or len(g_labels) == 0:
        return {k: 0.0 for k in ks}

    ranked = g_labels[np.argsort(-(q @ g.T), axis=1)]
    out = {}
    for k in ks:
        kk = min(k, ranked.shape[1])
        out[k] = float(np.mean((ranked[:, :kk] == q_labels[:, None]).any(axis=1)))
    return out


def mean_average_precision(q_emb, q_labels, g_emb, g_labels) -> float:
    """전체 순위를 반영하는 지표. Rank-1보다 분산이 작다."""
    q, g = _l2(q_emb), _l2(g_emb)
    q_labels, g_labels = np.asarray(q_labels), np.asarray(g_labels)
    if len(q_labels) == 0 or len(g_labels) == 0:
        return 0.0

    ranked = g_labels[np.argsort(-(q @ g.T), axis=1)]
    aps = []
    for i in range(len(q_labels)):
        rel = (ranked[i] == q_labels[i]).astype(np.float32)
        n_rel = rel.sum()
        if n_rel == 0:
            continue
        prec = np.cumsum(rel) / (np.arange(len(rel)) + 1)
        aps.append(float((prec * rel).sum() / n_rel))
    return float(np.mean(aps)) if aps else 0.0


def similarity_stats(emb: np.ndarray, labels: Iterable) -> Dict[str, float]:
    """intra/inter 클래스 코사인 유사도 분포.

    core/quality.py 의 일관성 점수와 같은 축이므로, 학습 중에 등록 적합도를
    미리 가늠하는 선행 지표가 된다.
    """
    emb = _l2(emb)
    labels = np.asarray(labels)
    n = len(labels)
    if n < 2:
        return {"intra_mean": 0.0, "inter_mean": 0.0, "separation": 0.0,
                "intra_p10": 0.0, "inter_p90": 0.0, "n_intra": 0, "n_inter": 0}

    sim = emb @ emb.T
    iu = np.triu_indices(n, k=1)
    same = labels[iu[0]] == labels[iu[1]]
    vals = sim[iu]
    intra, inter = vals[same], vals[~same]

    intra_mean = float(intra.mean()) if len(intra) else 0.0
    inter_mean = float(inter.mean()) if len(inter) else 0.0
    return {
        "intra_mean": intra_mean,
        "inter_mean": inter_mean,
        "separation": intra_mean - inter_mean,
        "intra_p10": float(np.quantile(intra, 0.1)) if len(intra) else 0.0,
        "inter_p90": float(np.quantile(inter, 0.9)) if len(inter) else 0.0,
        "n_intra": int(len(intra)),
        "n_inter": int(len(inter)),
    }


def identity_separation(embeddings: np.ndarray,
                        other_embeddings: Optional[np.ndarray] = None) -> Dict[str, float]:
    """한 개체의 응집도를 다른 개체들과의 거리 대비로 잰다.

    intra 절대값만 보면 모델이 바뀔 때 기준이 무너진다. ArcFace 는 절대 유사도가
    아니라 각도 마진을 최적화하므로, 학습이 진행되면 inter 가 0 으로 밀리면서
    intra 절대값도 함께 낮아질 수 있다. 등록 적합성에서 실제로 중요한 것은
    "이 고양이의 사진들이 다른 고양이보다 서로 더 닮았는가"이다.

    other_embeddings 가 없으면(첫 등록) inter 를 0 으로 두고 intra 를 그대로 쓴다.
    """
    emb = _l2(embeddings)
    n = len(emb)

    if n < 2:
        intra_mean = 0.0
    else:
        sim = emb @ emb.T
        iu = np.triu_indices(n, k=1)
        intra_mean = float(sim[iu].mean())

    if other_embeddings is None or len(other_embeddings) == 0:
        inter_mean = 0.0
    else:
        inter_mean = float((emb @ _l2(other_embeddings).T).mean())

    return {
        "intra_mean": intra_mean,
        "inter_mean": inter_mean,
        "separation": intra_mean - inter_mean,
    }


def genuine_impostor_scores(q_emb, q_labels, g_emb, g_labels,
                            unknown_mask: Optional[np.ndarray] = None):
    """genuine = 정답 개체와의 최대 유사도, impostor = 오답 개체 및 미등록 query의 최대 유사도.

    갤러리에 없는 개체(unknown)를 impostor에 포함해야 실제 오인식률을 재게 된다.
    """
    q, g = _l2(q_emb), _l2(g_emb)
    q_labels, g_labels = np.asarray(q_labels), np.asarray(g_labels)
    sim = q @ g.T

    if unknown_mask is None:
        unknown_mask = np.zeros(len(q_labels), dtype=bool)
    unknown_mask = np.asarray(unknown_mask, dtype=bool)

    genuine, impostor = [], []
    for i in range(len(q_labels)):
        if unknown_mask[i]:
            impostor.append(float(sim[i].max()))
            continue
        same = g_labels == q_labels[i]
        if same.any():
            genuine.append(float(sim[i][same].max()))
        if (~same).any():
            impostor.append(float(sim[i][~same].max()))

    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def threshold_at_far(genuine: np.ndarray, impostor: np.ndarray,
                     far: float = 0.01) -> Tuple[float, float]:
    """목표 FAR을 만족하는 임계값과 그때의 TAR."""
    genuine, impostor = np.asarray(genuine), np.asarray(impostor)
    if len(impostor) == 0:
        return 0.0, 1.0

    thr = float(np.quantile(impostor, 1.0 - far))
    tar = float(np.mean(genuine >= thr)) if len(genuine) else 0.0
    return thr, tar


def roc_auc_eer(genuine: np.ndarray, impostor: np.ndarray) -> Tuple[float, float]:
    """genuine/impostor 점수 분포에서 AUC와 EER을 구한다.

    임계값을 훑으며 (FAR, TAR) 궤적을 그리고 그 아래 면적이 AUC,
    FAR == 1 - TAR 이 되는 지점의 오류율이 EER 이다.

    표본이 한쪽만 있으면 판정할 것이 없다. impostor 가 없으면 완벽(1.0, 0.0),
    genuine 이 없으면 최악(0.0, 1.0) 으로 둔다 — 호출부가 분기하지 않게 하기 위함이다.
    """
    genuine = np.asarray(genuine, dtype=np.float64).ravel()
    impostor = np.asarray(impostor, dtype=np.float64).ravel()
    if len(impostor) == 0:
        return 1.0, 0.0
    if len(genuine) == 0:
        return 0.0, 1.0

    labels = np.r_[np.ones(len(genuine)), np.zeros(len(impostor))]
    scores = np.r_[genuine, impostor]
    order = np.argsort(-scores)
    labels = labels[order]

    tar = np.cumsum(labels) / len(genuine)
    far = np.cumsum(1.0 - labels) / len(impostor)
    auc = float(_trapezoid(tar, far))

    i = int(np.argmin(np.abs(far - (1.0 - tar))))
    eer = float((far[i] + 1.0 - tar[i]) / 2.0)
    return auc, eer
