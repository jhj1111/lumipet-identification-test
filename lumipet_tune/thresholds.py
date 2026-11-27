"""개체별 매칭 임계값을 DB 에 쓰지 않고 메모리에서 다시 계산한다.

`ExtractorModel._evaluate_and_save_profile` 과 같은 SQL · QualityMetrics 구성 ·
other_embeddings 로 `RegistrationQualityInspector.evaluate_identity` 를 부르되
`save_identity_profile` 은 부르지 않는다. 프로덕션 코드는 수정할 수 없어 입력 구성을
`_identity_inputs` 로 복제했다. 원본이 바뀌면 이 함수도 같이 맞춰야 하며,
`test_matches_stored_profile` 이 두 경로의 어긋남을 잡는다.
"""
from __future__ import annotations

import numpy as np

from lumipet.core.quality import QualityMetrics, RegistrationQualityInspector
from lumipet.models.extractor.embedding import EmbeddingStore


def _identity_inputs(store: EmbeddingStore, model_name: str, label: str):
    """`_evaluate_and_save_profile` 의 입력 구성 부분 (model.py 와 평행). 행이 없으면 None."""
    cursor = store.conn.cursor()
    cursor.execute(
        "SELECT embedding, aspect_ratio, blur_score, crop_w, crop_h, det_conf, quality_score "
        "FROM embeddings WHERE label = ? AND model_name = ?",
        (label, model_name),
    )
    rows = cursor.fetchall()
    if not rows:
        return None

    embs = np.vstack([np.frombuffer(r[0], dtype=np.float32) for r in rows])
    ratios = [r[1] if r[1] is not None else 1.0 for r in rows]
    qualities = [
        QualityMetrics(
            blur_score=r[2] or 0.0,
            crop_w=r[3] or 0,
            crop_h=r[4] or 0,
            aspect_ratio=r[1] or 1.0,
            det_conf=r[5] or 1.0,
            is_valid=True,
            quality_score=r[6] or 0.0,
        )
        for r in rows
    ]

    cursor.execute(
        "SELECT embedding FROM embeddings WHERE label != ? AND model_name = ?",
        (label, model_name),
    )
    other_rows = cursor.fetchall()
    other_embs = (
        np.vstack([np.frombuffer(r[0], dtype=np.float32) for r in other_rows])
        if other_rows
        else None
    )
    return embs, ratios, qualities, other_embs


def identity_thresholds(
    store: EmbeddingStore,
    model_name: str,
    inspector: RegistrationQualityInspector,
    ratio: float,
) -> dict[str, float]:
    """ratio 로 개체별 임계값을 재계산해 {label: threshold} 로 돌려준다 (DB 불변).

    inspector.identity_threshold_ratio 는 호출 동안만 바꾸고 반드시 원복한다.
    임계값을 추정하지 못한 개체(threshold is None)는 결과에서 뺀다.
    """
    original = inspector.identity_threshold_ratio
    inspector.identity_threshold_ratio = ratio
    result: dict[str, float] = {}
    try:
        for label in store.list_labels():
            inputs = _identity_inputs(store, model_name, label)
            if inputs is None:
                continue
            embs, ratios, qualities, other_embs = inputs
            report = inspector.evaluate_identity(
                embeddings=embs,
                aspect_ratios=ratios,
                qualities=qualities,
                label=label,
                other_embeddings=other_embs,
            )
            if report.threshold is not None:
                result[label] = float(report.threshold)
    finally:
        inspector.identity_threshold_ratio = original
    return result
