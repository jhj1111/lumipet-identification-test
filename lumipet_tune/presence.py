"""기준 검출 · 등장 구간 — 고정 분모 T 를 만든다.

구간은 반열림 프레임 범위 [start, end) (0 기반) 이다.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import matplotlib
import numpy as np

from lumipet_tune.config import Video

CAT_CLASS = 15


def intervals_from_hits(
    hits: np.ndarray, fps: float, fill_gap_s: float, min_segment_s: float
) -> list[tuple[int, int]]:
    """프레임별 검출 여부 → 구간 목록.

    fill_gap_s 보다 엄밀히 짧은 끊김을 먼저 메우고, 그 뒤
    min_segment_s 보다 엄밀히 짧은 구간을 버린다.
    """
    h = np.asarray(hits, dtype=bool)
    if h.size == 0:
        return []
    padded = np.concatenate([[0], h.astype(np.int8), [0]])
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    segs = [(int(s), int(e)) for s, e in zip(starts, ends)]

    max_gap = round(fill_gap_s * fps)
    merged: list[list[int]] = []
    for s, e in segs:
        if merged and s - merged[-1][1] < max_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    min_len = round(min_segment_s * fps)
    return [(s, e) for s, e in merged if e - s >= min_len]


@dataclass
class Presence:
    video: str
    fps: float
    n_frames: int
    intervals: list[tuple[int, int]]
    source: Literal["auto", "manual"]
    settings_hash: str

    def mask(self) -> np.ndarray:
        m = np.zeros(self.n_frames, dtype=bool)
        for s, e in self.intervals:
            m[s:e] = True
        return m

    @property
    def T_frames(self) -> int:
        return int(sum(e - s for s, e in self.intervals))

    @property
    def T_seconds(self) -> float:
        return self.T_frames / self.fps if self.fps else 0.0


def _settings_hash(settings: dict, manual: list[tuple[int, int]] | None) -> str:
    payload: dict[str, Any] = {
        "weights": settings["weights"],
        "conf": settings["conf"],
        "fill_gap_s": settings["fill_gap_s"],
        "min_segment_s": settings["min_segment_s"],
        "classes": [CAT_CLASS],
    }
    if manual is not None:
        payload["manual"] = [list(x) for x in manual]
    blob = json.dumps(payload, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def _probe(path: str) -> tuple[float, int]:
    """(fps, 프레임 수). 프레임 수는 헤더를 믿지 않고 grab 으로 센다."""
    if not Path(path).exists():
        raise FileNotFoundError(f"영상 파일이 없다: {path}")
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError(f"영상을 열 수 없다: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not fps > 0:
            raise ValueError(f"영상 fps 를 알 수 없다: {path}")
        n = 0
        while cap.grab():
            n += 1
    finally:
        cap.release()
    return fps, n


def _manual_intervals(present, fps: float, n_frames: int) -> list[tuple[int, int]]:
    """초 단위 수동 구간 → 프레임 구간 (범위 자르기 + 겹침 병합)."""
    segs = []
    for s, e in present:
        a = min(max(round(s * fps), 0), n_frames)
        b = min(max(round(e * fps), 0), n_frames)
        if b > a:
            segs.append((a, b))
    segs.sort()
    merged: list[list[int]] = []
    for a, b in segs:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _load_detector(weights: str):
    """ultralytics YOLO 를 늦게 import 해 불러온다 (테스트 교체 지점)."""
    from ultralytics import YOLO

    return YOLO(weights)


def detect_presence(video: Video, settings: dict) -> Presence:
    """수동 구간이 있으면 그대로, 없으면 기준 검출기로 등장 구간을 만든다."""
    fps, n_frames = _probe(video.path)
    if video.present:
        intervals = _manual_intervals(video.present, fps, n_frames)
        return Presence(video.path, fps, n_frames, intervals, "manual",
                        _settings_hash(settings, intervals))

    model = _load_detector(settings["weights"])
    hits: list[bool] = []
    for r in model(video.path, stream=True, classes=[CAT_CLASS],
                   conf=settings["conf"], verbose=False):
        hits.append(len(r.boxes) > 0)
    n = len(hits)
    intervals = intervals_from_hits(
        np.array(hits, dtype=bool), fps, settings["fill_gap_s"], settings["min_segment_s"]
    )
    return Presence(video.path, fps, n, intervals, "auto", _settings_hash(settings, None))


def save_presence(p: Presence, path) -> None:
    d = asdict(p)
    d["intervals"] = [list(x) for x in p.intervals]
    Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def load_presence(path) -> Presence:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    d["intervals"] = [tuple(x) for x in d["intervals"]]
    return Presence(**d)


def _pick_indices(start: int, end: int, k: int) -> list[int]:
    n = end - start
    if n <= 0:
        return []
    k = min(k, n)
    return sorted({start + int((i + 0.5) * n / k) for i in range(k)})


def _read_frame(cap, idx: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def contact_sheet(p: Presence, video_path: str, out_png: Path, per_segment: int = 3) -> None:
    """상단 타임라인 띠 + 구간별 균등 간격 대표 프레임 격자를 PNG 로 저장한다."""
    from matplotlib import font_manager

    # 한글 글꼴이 있으면 쓴다 (전역 rcParams 는 건드리지 않는다)
    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [n for n in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic") if n in have]
    rc = {"font.family": fonts[:1]} if fonts else {}
    with matplotlib.rc_context(rc):
        _draw_sheet(p, video_path, out_png, per_segment)


def _draw_sheet(p: Presence, video_path: str, out_png: Path, per_segment: int) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = [(s, e, _pick_indices(s, e, per_segment)) for s, e in p.intervals]
    n_rows = len(rows)
    ncols = max([len(r[2]) for r in rows], default=1)
    fig = Figure(figsize=(3 * ncols, 1.2 + 2.4 * max(n_rows, 1)))
    gs = fig.add_gridspec(n_rows + 1, ncols, height_ratios=[0.5] + [2] * n_rows)

    band = fig.add_subplot(gs[0, :])
    band.imshow(p.mask()[None, :], aspect="auto", cmap="Greens", vmin=0, vmax=1.3,
                extent=(0, max(p.n_frames, 1), 0, 1))
    band.set_yticks([])
    band.set_xlabel("프레임")
    band.set_title(f"{Path(p.video).name}  T={p.T_seconds:.1f}초 ({p.source})")

    if n_rows == 0:
        fig.text(0.5, 0.4, "구간 없음", ha="center", va="center", fontsize=16)
    else:
        cap = cv2.VideoCapture(video_path)
        try:
            for r, (s, e, idxs) in enumerate(rows, start=1):
                for c in range(ncols):
                    ax = fig.add_subplot(gs[r, c])
                    ax.axis("off")
                    if c < len(idxs):
                        img = _read_frame(cap, idxs[c])
                        if img is not None:
                            ax.imshow(img)
                        ax.set_title(f"[{s},{e}) #{idxs[c]}", fontsize=8)
        finally:
            cap.release()

    FigureCanvasAgg(fig)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=80)
