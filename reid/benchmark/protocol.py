from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from reid.benchmark.dataset import BenchmarkSet
from reid.core import metrics


def _label_max(sims: np.ndarray, gallery_labels: np.ndarray, label: str) -> np.ndarray:
    """질의별로 해당 개체 갤러리와의 최대 유사도."""
    col = gallery_labels == label
    return sims[:, col].max(axis=1)


def resample_track_indices(track_groups: Sequence[Sequence[int]],
                           rng: np.random.Generator) -> np.ndarray:
    """트랙을 복원추출해 인덱스를 이어붙인다.

    한 트랙 안의 프레임은 같은 장면·같은 조명·같은 자세라 서로 독립이 아니다. 프레임을
    개별 재표본하면 표본 수를 실제보다 훨씬 크게 잡은 셈이 되어 신뢰구간이 과소평가되고,
    없는 차이를 유의하다고 읽게 된다. 실효 표본은 크롭이 아니라 트랙이다.
    """
    groups = [np.asarray(g, dtype=int) for g in track_groups]
    if not groups:
        return np.empty(0, dtype=int)
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[i] for i in pick])


def resample_stratified(groups_by_label: Dict[str, Sequence[Sequence[int]]],
                       rng: np.random.Generator) -> np.ndarray:
    """개체별로 트랙을 복원추출한다.

    평평하게 재표본하면 트랙이 적은 개체가 draw 에서 통째로 빠지고, 그 draw 의 평균은
    남은 개체들만의 평균이 된다. 그러면 신뢰구간이 '표본 불확실성'이 아니라
    '어느 개체가 뽑혔는가'를 재게 된다 — test split 에서 white 가 트랙 2개뿐이라
    200회 중 28회 draw 에서 사라졌던 것이 그 예다.
    """
    out = []
    for label in sorted(groups_by_label):
        groups = [np.asarray(g, dtype=int) for g in groups_by_label[label]]
        if not groups:
            continue
        pick = rng.integers(0, len(groups), len(groups))
        out.append(np.concatenate([groups[i] for i in pick]))
    return np.concatenate(out) if out else np.empty(0, dtype=int)


def _per_identity(sims: np.ndarray, q_labels: np.ndarray, gallery_labels: np.ndarray,
                  idx: np.ndarray, far: float, min_samples: int,
                  allowed: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, float]]:
    """인덱스 부분집합에 대한 개체별 지표. 부트스트랩이 이 함수를 반복 호출한다.

    genuine 과 impostor 는 **같은 척도**여야 한다. 둘 다 gallery[L] 과의 최대 유사도로
    잰다. 갤러리에서 L 을 빼고 다른 갤러리로 채점하면 척도가 달라지는데, 개체마다
    점수 척도가 다르다는 것이 애초에 개체별 임계값을 도입한 이유다(커밋 e0aed17).

    allowed 를 주면 그 개체만 계산한다. 부트스트랩이 draw 마다 다른 개체 집합을
    평균하지 않도록 점추정의 개체 집합으로 고정하는 데 쓴다.
    """
    sub = sims[idx]
    sub_labels = q_labels[idx]
    out: Dict[str, Dict[str, float]] = {}

    targets = sorted(set(gallery_labels)) if allowed is None else sorted(allowed)
    for label in targets:
        gen_mask = sub_labels == label
        if gen_mask.sum() < min_samples:
            continue

        genuine = _label_max(sub[gen_mask], gallery_labels, label)
        # L 이 아닌 모든 질의(다른 등록 개체 + 미등록 개체)가 오탐 후보다
        impostor = _label_max(sub[~gen_mask], gallery_labels, label)

        if len(impostor) == 0:
            continue

        auc, eer = metrics.roc_auc_eer(genuine, impostor)
        thr, tar = metrics.threshold_at_far(genuine, impostor, far=far)
        out[label] = {
            "tar": tar, "eer": eer, "auc": auc, "threshold": thr,
            "genuine_mean": float(np.mean(genuine)),
            "impostor_mean": float(np.mean(impostor)),
            "n_genuine": int(len(genuine)), "n_impostor": int(len(impostor)),
        }
    return out


def _means(per_identity: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    def m(key: str) -> float:
        return float(np.mean([v[key] for v in per_identity.values()]))
    return {"deploy_tar_far1": m("tar"), "deploy_eer": m("eer"),
            "deploy_auc": m("auc"), "deploy_genuine": m("genuine_mean")}


def evaluate(bench: BenchmarkSet, query_emb: np.ndarray, gallery_emb: np.ndarray,
             gallery_labels: np.ndarray, *, far: float = 0.01,
             min_samples: int = 30, bootstrap: int = 0,
             seed: int = 0) -> Dict[str, Any]:
    """개체별로 genuine/impostor 를 만들고 지표를 낸 뒤 평균한다.

    운영이 개체별 임계값으로 판정하므로 지표도 같은 구조여야 한다. 전역 임계값
    하나로는 개체마다 다른 점수 스케일을 감당하지 못한다(명세 §1).

    impostor 는 라벨이 L 이 아닌 모든 질의(다른 등록 개체 + 미등록 개체)를 gallery[L] 로
    채점한 값이다. genuine 과 같은 척도라야 임계값이 의미를 갖는다.

    bootstrap > 0 이면 **트랙 단위** 복원추출로 95% 신뢰구간을 함께 낸다. 점추정만
    보고하면 잡음을 개선으로 오독하게 된다 — 실제로 프레임 단위 재표본으로 구간을
    3배 좁게 잡아 없는 차이를 유의하다고 판단한 전례가 있다.
    """
    query_emb = np.asarray(query_emb, dtype=np.float32)
    gallery_emb = np.asarray(gallery_emb, dtype=np.float32)
    gallery_labels = np.asarray(gallery_labels)
    q_labels = bench.labels

    sims = query_emb @ gallery_emb.T
    full = np.arange(len(q_labels))

    per_identity = _per_identity(sims, q_labels, gallery_labels, full, far, min_samples)
    if not per_identity:
        raise ValueError(
            f"평가 가능한 등록 개체가 없다. genuine 표본이 min_samples={min_samples} 이상이고 "
            f"오탐 표본(다른 개체 질의)이 있는 개체가 하나도 없다. 검증 세트 라벨을 확인할 것."
        )

    result: Dict[str, Any] = dict(_means(per_identity))
    result["deploy_n_ids"] = len(per_identity)
    result["per_identity"] = per_identity

    if bootstrap > 0:
        # 개체 집합을 점추정과 동일하게 고정하고, 개체 안에서만 트랙을 재표본한다.
        keep = list(per_identity)
        groups_by_label: Dict[str, List[List[int]]] = {L: [] for L in keep}
        other: List[List[int]] = []
        for g in bench.track_indices:
            labs = set(q_labels[np.asarray(g, dtype=int)])
            owner = next((L for L in keep if L in labs), None)
            (groups_by_label[owner] if owner else other).append(list(g))
        if other:
            groups_by_label["__other__"] = other

        rng = np.random.default_rng(seed)
        draws: Dict[str, List[float]] = {k: [] for k in
                                         ("deploy_tar_far1", "deploy_eer", "deploy_auc")}
        for _ in range(int(bootstrap)):
            idx = resample_stratified(groups_by_label, rng)
            pid = _per_identity(sims, q_labels, gallery_labels, idx,
                                far, min_samples, allowed=keep)
            if len(pid) != len(keep):
                continue
            means = _means(pid)
            for k in draws:
                draws[k].append(means[k])
        for k, vals in draws.items():
            if vals:
                lo, hi = np.percentile(vals, [2.5, 97.5])
                result[f"{k}_ci"] = [float(lo), float(hi)]
        result["deploy_bootstrap"] = int(bootstrap)

    return result
