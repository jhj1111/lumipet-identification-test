"""영상 1개를 고정 분모 T 에 대해 채점한다.

입력은 NAS 가 기록하는 그대로의 rows (FrameCollector) 와 summary (summarize) 이다.
트랙 라벨 · known 여부는 summary 값을 그대로 쓴다. track_id == -1 (NO_TRACK) 행도
summarize 가 하나의 트랙으로 묶으므로 여기서도 같은 트랙으로 취급한다 (운영과 일관).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from lumipet_tune.presence import Presence

# 프레임 판정 코드
OUT_UNDETECTED = 0
OUT_UNKNOWN = 1
OUT_CORRECT = 2
OUT_MIS = 3


class ScoreError(ValueError):
    """채점할 수 없는 영상 (T = 0 등)."""


@dataclass
class VideoScore:
    T_frames: int
    correct_frames: int
    mis_frames: int
    miss_unknown_frames: int
    miss_undetected_frames: int
    n_records: int
    n_mis_records: int
    n_unknown_records: int
    n_detections: int
    mis_records_outside: int
    mis_rate: float
    miss_rate: float
    correct_rate: float
    se_mis: float
    se_miss: float


def frame_to_index(frame_idx: int) -> int:
    """FrameCollector 의 frame_idx (1 기반) → Presence 프레임 인덱스 (0 기반)."""
    return int(frame_idx) - 1


def _track_frames(rows: list[dict[str, Any]], n_frames: int) -> dict[int, np.ndarray]:
    """트랙별로 행이 있는 프레임 인덱스 (0 기반, 정렬 · 중복 제거, 범위 밖 제외)."""
    acc: dict[int, list[int]] = {}
    for r in rows:
        i = frame_to_index(r["frame_idx"])
        if 0 <= i < n_frames:
            acc.setdefault(r["track_id"], []).append(i)
    return {t: np.unique(v) for t, v in acc.items()}


def _track_class(entry: dict[str, Any], truth: str) -> int:
    if not entry["is_known"]:
        return OUT_UNKNOWN
    return OUT_CORRECT if entry["cat_id"] == truth else OUT_MIS


def classify_frames(
    rows: list[dict[str, Any]], summary: list[dict[str, Any]], truth: str, mask: np.ndarray
) -> np.ndarray:
    """프레임별 판정 (길이 = len(mask)). T 밖 프레임도 같은 규칙으로 채운다.

    트랙은 행이 있는 프레임만 덮는다 (첫~끝 구간이 아님).
    우선순위: 오기록 > 정답 > Unknown > 미검출.
    """
    n = len(mask)
    out = np.full(n, OUT_UNDETECTED, dtype=np.int8)
    label = {s["track_id"]: _track_class(s, truth) for s in summary}
    for tid, frames in _track_frames(rows, n).items():
        if tid not in label:
            raise ValueError(f"summary 에 없는 트랙 {tid}")
        # 코드 값이 우선순위 순서이므로 최댓값을 취한다
        out[frames] = np.maximum(out[frames], label[tid])
    return out


def _owners(rows: list[dict[str, Any]], n: int) -> np.ndarray:
    """프레임마다 덮는 트랙 중 가장 낮은 track_id (없으면 np.iinfo.max)."""
    owner = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    for tid, frames in _track_frames(rows, n).items():
        owner[frames] = np.minimum(owner[frames], tid)
    return owner


def _cluster_se(clusters: list[np.ndarray], outcome: np.ndarray, code: int, T: int) -> float:
    """비율 추정량 선형화 군집 표준오차. 군집 < 2 이면 0."""
    n = len(clusters)
    if n < 2:
        return 0.0
    y = np.array([(outcome[c] == code).sum() for c in clusters], dtype=float)
    t = np.array([len(c) for c in clusters], dtype=float)
    r = y.sum() / T
    return float(np.sqrt(n / (n - 1) * np.sum((y - r * t) ** 2)) / T)


def _clusters(rows: list[dict[str, Any]], outcome: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    """T 안의 군집: 트랙별 (겹치면 낮은 track_id 귀속) + 미검출 연속 구간 하나씩."""
    n = len(mask)
    owner = _owners(rows, n)
    none = np.iinfo(np.int64).max
    out: list[np.ndarray] = []
    for tid in np.unique(owner[mask & (owner != none)]):
        out.append(np.flatnonzero(mask & (owner == tid)))
    und = mask & (owner == none)
    if und.any():
        idx = np.flatnonzero(und)
        out.extend(np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1))
    return out


def score_video(
    rows: list[dict[str, Any]], summary: list[dict[str, Any]], presence: Presence, truth: str
) -> VideoScore:
    mask = presence.mask()
    T = int(mask.sum())
    if T == 0:
        raise ScoreError(f"등장 구간 T 가 0 프레임입니다: {presence.video}")

    outcome = classify_frames(rows, summary, truth, mask)
    inT = outcome[mask]
    correct = int((inT == OUT_CORRECT).sum())
    mis = int((inT == OUT_MIS).sum())
    unknown = int((inT == OUT_UNKNOWN).sum())
    undetected = int((inT == OUT_UNDETECTED).sum())

    tf = _track_frames(rows, len(mask))
    mis_tracks = [s["track_id"] for s in summary if _track_class(s, truth) == OUT_MIS]
    outside = sum(1 for t in mis_tracks if t in tf and not mask[tf[t]].any())

    clusters = _clusters(rows, outcome, mask)
    return VideoScore(
        T_frames=T,
        correct_frames=correct,
        mis_frames=mis,
        miss_unknown_frames=unknown,
        miss_undetected_frames=undetected,
        n_records=len(summary),
        n_mis_records=len(mis_tracks),
        n_unknown_records=sum(1 for s in summary if not s["is_known"]),
        n_detections=len(rows),
        mis_records_outside=outside,
        mis_rate=mis / T,
        miss_rate=(unknown + undetected) / T,
        correct_rate=correct / T,
        se_mis=_cluster_se(clusters, outcome, OUT_MIS, T),
        se_miss=_cluster_miss_se(clusters, outcome, T),
    )


def _cluster_miss_se(clusters: list[np.ndarray], outcome: np.ndarray, T: int) -> float:
    """miss = Unknown + 미검출 프레임. 군집 SE 는 _cluster_se 와 같은 식."""
    miss = np.where((outcome == OUT_UNKNOWN) | (outcome == OUT_UNDETECTED), 1, 0).astype(np.int8)
    return _cluster_se(clusters, miss, 1, T)
