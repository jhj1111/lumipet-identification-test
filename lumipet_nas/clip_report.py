"""영상 1개의 결과 정리: 프레임 · 박스 상세, 트랙 요약, 실행 메타."""

import csv
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

FRAME_COLUMNS = ["frame_idx", "video_ms", "wall_time", "track_id", "x1", "y1", "x2", "y2",
                 "det_conf", "cat_id", "similarity", "is_known", "track_state", "matched_now"]
SUMMARY_COLUMNS = ["track_id", "cat_id", "is_known", "first_seen", "last_seen", "duration_s",
                   "n_frames", "sim_mean", "sim_max", "vote_share", "final_state", "bbox_area_mean"]

NO_TRACK = -1


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="milliseconds")


class FrameCollector:
    """predict 의 on_frame(idx, total, results) 콜백. 박스마다 한 행을 쌓는다 (idx 는 1부터)."""

    def __init__(self, fps: float, video_start: datetime) -> None:
        self.fps = fps if fps and fps > 0 else 1.0
        self.video_start = video_start
        self.rows: List[Dict[str, Any]] = []
        self.frames = 0

    def __call__(self, idx: int, total: int, res: Any) -> None:
        self.frames = max(self.frames, idx)
        if res is None or not getattr(res, "boxes", None):
            return
        video_ms = round((idx - 1) * 1000.0 / self.fps)
        wall = _iso(self.video_start + timedelta(milliseconds=video_ms))
        matches = list(res.match_results or [])
        states = list(getattr(res, "track_states", []) or [])
        matched = list(getattr(res, "matched_now", []) or [])
        for i, box in enumerate(res.boxes):
            m = matches[i] if i < len(matches) else None
            self.rows.append({
                "frame_idx": idx,
                "video_ms": video_ms,
                "wall_time": wall,
                "track_id": box.track_id if box.track_id is not None else NO_TRACK,
                "x1": round(float(box.x1), 1), "y1": round(float(box.y1), 1),
                "x2": round(float(box.x2), 1), "y2": round(float(box.y2), 1),
                "det_conf": round(float(box.conf), 4),
                "cat_id": m.cat_id if m else "Unknown",
                "similarity": round(float(m.similarity), 4) if m and m.similarity is not None else 0.0,
                "is_known": bool(m.is_known) if m else False,
                "track_state": states[i] if i < len(states) else None,
                "matched_now": bool(matched[i]) if i < len(matched) else False,
            })


def summarize(rows: List[Dict[str, Any]], video_start: datetime) -> List[Dict[str, Any]]:
    """트랙별 요약. 라벨은 트랙 안에서 프레임 수가 가장 많은 known 라벨 (없으면 Unknown)."""
    by_track: Dict[int, List[Dict[str, Any]]] = {}
    for r in rows:
        by_track.setdefault(r["track_id"], []).append(r)

    out = []
    for tid, trs in by_track.items():
        known = Counter(r["cat_id"] for r in trs if r["is_known"])
        label = known.most_common(1)[0][0] if known else "Unknown"
        label_rows = [r for r in trs if r["cat_id"] == label]
        sims = [r["similarity"] for r in label_rows]
        first_ms, last_ms = trs[0]["video_ms"], trs[-1]["video_ms"]
        out.append({
            "track_id": tid,
            "cat_id": label,
            "is_known": bool(known),
            "first_seen": _iso(video_start + timedelta(milliseconds=first_ms)),
            "last_seen": _iso(video_start + timedelta(milliseconds=last_ms)),
            "duration_s": round((last_ms - first_ms) / 1000.0, 3),
            "n_frames": len(trs),
            "sim_mean": round(sum(sims) / len(sims), 4) if sims else 0.0,
            "sim_max": round(max(sims), 4) if sims else 0.0,
            "vote_share": round(len(label_rows) / len(trs), 4),
            "final_state": trs[-1]["track_state"],
            "bbox_area_mean": round(sum((r["x2"] - r["x1"]) * (r["y2"] - r["y1"]) for r in trs) / len(trs), 1),
            # CSV 에는 쓰지 않는다 (SUMMARY_COLUMNS 밖). 타임라인이 영상 내 시간을 표시하는 데 쓴다.
            "start_ms": first_ms,
            "end_ms": last_ms,
        })
    out.sort(key=lambda s: (s["first_seen"], s["track_id"]))
    return out


def write_csv(path: Path, columns: List[str], rows: List[Dict[str, Any]]) -> None:
    """헤더는 항상 쓴다 (고양이가 안 나온 영상도 처리 기록이 남아야 한다)."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def format_offset(ms: int) -> str:
    """영상 내 위치. 1시간 미만은 MM:SS.s, 이상은 H:MM:SS.s"""
    tenths = int(round(ms / 100.0))
    h, rem = divmod(tenths, 36000)
    m, rem = divmod(rem, 600)
    s, t = divmod(rem, 10)
    return f"{h}:{m:02d}:{s:02d}.{t}" if h else f"{m:02d}:{s:02d}.{t}"


def write_timeline(path: Path, summary: List[Dict[str, Any]], stem: str, source_name: str,
                   video_start: datetime, duration_s: float) -> None:
    """사람이 바로 읽는 요약. 개체(트랙)마다 한 줄: 영상 내 구간 · 라벨 · 머문 시간 · 유사도."""
    lines = [
        f"# {stem} · {source_name}",
        f"# 영상 시작 {video_start.strftime('%Y-%m-%d %H:%M:%S')} · 길이 {duration_s:.1f}초 · 검출 {len(summary)}건",
    ]
    for s in sorted(summary, key=lambda s: (s["start_ms"], s["track_id"])):
        label = s["cat_id"] if s["is_known"] else "미확인"
        line = (f"{format_offset(s['start_ms'])} ~ {format_offset(s['end_ms'])}  {label}  "
                f"{(s['end_ms'] - s['start_ms']) / 1000.0:.1f}초")
        if s["is_known"]:
            line += f"  유사도 {s['sim_mean']:.2f}"
        lines.append(line)
    if not summary:
        lines.append("검출된 개체 없음")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_meta(path: Path, meta: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
