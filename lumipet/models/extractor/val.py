from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from lumipet.core import metrics
from lumipet.data.loader import CatDataLoader, build_openset_items
from lumipet.engine.validator import BaseValidator
from lumipet.utils.logger import LOGGER


def _score(sim: np.ndarray, q_labels: np.ndarray, q_unknown: np.ndarray,
           g_labels: np.ndarray, rows: np.ndarray, far: float) -> Dict[str, float]:
    """유사도 행렬에서 mAP · Rank-1 · TAR@FAR 을 낸다.

    `lumipet.core.metrics` 와 정의가 같다(`tests/test_val_openset.py` 가 매번 대조한다).
    부트스트랩이 수백 번 돌기 때문에 임베딩을 다시 곱하지 않는 경로가 따로 필요하다.
    """
    s, lab, unk = sim[rows], q_labels[rows], q_unknown[rows]
    known = ~unk

    ranked = g_labels[np.argsort(-s[known], axis=1)]
    hit = ranked == lab[known][:, None]
    n_rel = hit.sum(axis=1)
    found = n_rel > 0
    prec = np.cumsum(hit, axis=1) / (np.arange(hit.shape[1]) + 1)

    same = g_labels[None, :] == lab[:, None]
    genuine = s[known].max(axis=1, where=same[known], initial=-1.0)
    impostor = s[known].max(axis=1, where=~same[known], initial=-1.0)
    if unk.any():
        impostor = np.concatenate([impostor, s[unk].max(axis=1)])
    thr = float(np.quantile(impostor, 1.0 - far))

    return {
        "map": float(((prec * hit).sum(axis=1)[found] / n_rel[found]).mean()) if found.any() else 0.0,
        "rank1": float(hit[:, 0].mean()),
        "rank5": float(hit[:, :5].any(axis=1).mean()),
        "thr": thr,
        "tar": float((genuine >= thr).mean()) if len(genuine) else 0.0,
    }


class ExtractorValidator(BaseValidator):
    """임의 데이터셋을 개방형(open-set) 프로토콜로 평가한다.

    `dataset_path` 의 개체를 장수 내림차순으로 갈라 앞 `openset_known_ratio` 를 갤러리에
    등록하고 나머지는 미등록 개체로 둔다. 등록되지 않은 개체가 있어야 FAR 이 의미를 갖는다.
    분할 규칙은 학습 홀드아웃과 같은 `build_openset_items` 를 쓴다.

    학습에 쓰지 않은 데이터셋을 지정하면 교차 데이터셋 평가가 된다. 일반화 성능을
    보고하는 표준 방식이고, 학습 홀드아웃만으로는 볼 수 없는 도메인 이동을 드러낸다.

    검출기는 거치지 않는다. 대상이 이미 개체별 크롭 폴더이고, 크롭에 검출기를 다시 돌리면
    검출 실패한 이미지가 조용히 빠져 지표가 왜곡된다. 파이프라인 통합 동작은 predict 로 본다.
    """

    def _embed(self, paths: List[str], pipeline: Any) -> np.ndarray:
        batch = int(getattr(self.cfg, "batch_size", 32))
        out = []
        for i in range(0, len(paths), batch):
            crops = []
            for p in paths[i:i + batch]:
                im = cv2.imread(p)
                if im is None:
                    raise FileNotFoundError(f"평가 이미지를 읽지 못했다: {p}")
                crops.append(im)
            out.append(np.asarray(pipeline.extractor.predict_batch(crops), dtype=np.float32))
        emb = np.vstack(out) if out else np.empty((0, 0), dtype=np.float32)
        return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)

    def validate(self, pipeline: Optional[Any] = None) -> Dict[str, Any]:
        if pipeline is None:
            raise ValueError("pipeline 이 필요하다.")

        root = Path(str(getattr(self.cfg, "dataset_path", "")))
        if not root.is_dir():
            raise ValueError(f"dataset_path 가 디렉터리가 아니다: {root}")

        loader = CatDataLoader(str(root), imgsz=self.cfg.imgsz,
                               min_images_per_id=getattr(self.cfg, "min_images_per_id", 4))
        if not loader.images_by_label:
            raise ValueError(f"dataset_path 에서 개체를 찾지 못했다: {root}")

        gallery, query, unknown, known_ids, unknown_ids = build_openset_items(
            loader.images_by_label, sorted(loader.images_by_label),
            known_ratio=float(getattr(self.cfg, "openset_known_ratio", 0.7)))

        LOGGER.info(f"[val] {root.name}: 개체 {len(loader.images_by_label)} "
                    f"(등록 {len(known_ids)} / 미등록 {len(unknown_ids)}) · "
                    f"gallery {len(gallery)}장 · query {len(query)}장")

        g_emb = self._embed([p for p, _ in gallery], pipeline)
        q_emb = self._embed([p for p, _ in query], pipeline)
        g_lab = np.array([l for _, l in gallery])
        q_lab = np.array([l for _, l in query])
        q_unk = np.asarray(unknown, dtype=bool)
        sim = q_emb @ g_emb.T

        # 부트스트랩과 대조 테스트에서 쓴다
        self._last_scores = (sim, q_lab, q_unk, g_lab)
        self._last_q, self._last_g = q_emb, g_emb

        kn = ~q_unk
        ranks = metrics.rank_k_accuracy(q_emb[kn], q_lab[kn], g_emb, g_lab, ks=(1, 5))
        genuine, impostor = metrics.genuine_impostor_scores(q_emb, q_lab, g_emb, g_lab, q_unk)
        auc, eer = metrics.roc_auc_eer(genuine, impostor)

        result: Dict[str, Any] = {
            "n_ids": len(loader.images_by_label),
            "n_known": len(known_ids),
            "n_unknown": len(unknown_ids),
            "n_gallery": len(gallery),
            "n_query": len(query),
            "map": metrics.mean_average_precision(q_emb[kn], q_lab[kn], g_emb, g_lab),
            "rank1": ranks.get(1, 0.0),
            "rank5": ranks.get(5, 0.0),
            "auc": auc,
            "eer": eer,
        }

        far_targets = [float(f) for f in getattr(self.cfg, "far_targets", [0.01, 0.001])]
        for far in far_targets:
            thr, tar = metrics.threshold_at_far(genuine, impostor, far=far)
            result[f"thr_far{far * 100:g}"] = thr
            result[f"tar_at_far{far * 100:g}"] = tar

        self._bootstrap(result, far_targets[0] if far_targets else 0.01,
                        q_lab, known_ids, unknown_ids)
        self._log(result, far_targets)
        return result

    def _bootstrap(self, result: Dict[str, Any], far: float, q_labels: np.ndarray,
                   known_ids: List[str], unknown_ids: List[str]) -> None:
        """개체 단위 재표본으로 구간을 낸다.

        갤러리는 고정하고 query 개체만 다시 뽑는다. 갤러리째 재표본하면 복제된 개체의
        같은 이미지가 서로 임포스터가 되어 FAR 이 무너진다. 등록/미등록은 따로 층화한다 —
        평평하게 뽑으면 개체가 적은 쪽이 draw 에서 통째로 빠진다.
        """
        draws = int(getattr(self.cfg, "val_bootstrap", 500))
        if draws <= 0:
            return

        sim, q_lab, q_unk, g_lab = self._last_scores
        rows_by_id = {l: np.where(q_labels == l)[0] for l in set(q_labels.tolist())}
        rng = np.random.default_rng(0)
        acc: Dict[str, List[float]] = {"map": [], "rank1": [], "tar": []}
        for _ in range(draws):
            ids = list(rng.choice(known_ids, len(known_ids)))
            if unknown_ids:
                ids += list(rng.choice(unknown_ids, len(unknown_ids)))
            rows = np.concatenate([rows_by_id[i] for i in ids])
            s = _score(sim, q_lab, q_unk, g_lab, rows, far)
            for k in acc:
                acc[k].append(s[k])

        for key, values in acc.items():
            lo, hi = np.percentile(values, [2.5, 97.5])
            name = f"tar_at_far{far * 100:g}" if key == "tar" else key
            result[f"{name}_ci"] = (float(lo), float(hi))

    def _log(self, result: Dict[str, Any], far_targets: List[float]) -> None:
        def band(key: str) -> str:
            ci = result.get(f"{key}_ci")
            return f"  [{ci[0] * 100:.1f} – {ci[1] * 100:.1f}]" if ci else ""

        LOGGER.info(f"[val] mAP {result['map'] * 100:.1f}%{band('map')} · "
                    f"Rank-1 {result['rank1'] * 100:.1f}%{band('rank1')} · "
                    f"Rank-5 {result['rank5'] * 100:.1f}%")
        LOGGER.info(f"[val] AUC {result['auc'] * 100:.1f}% · EER {result['eer'] * 100:.1f}%")
        for far in far_targets:
            key = f"tar_at_far{far * 100:g}"
            LOGGER.info(f"[val] FAR {far * 100:g}% → 임계값 {result[f'thr_far{far * 100:g}']:.3f} · "
                        f"TAR {result[key] * 100:.1f}%{band(key)}")
