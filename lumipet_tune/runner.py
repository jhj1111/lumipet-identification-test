"""실행기 — 설계점 1개를 실제 ReID 파이프라인에 통과시키고 runs.csv 에 누적한다."""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from lumipet.models.reid.predict import ReIdPredictor
from lumipet.utils import calculate_md5, get_cfg_path
from lumipet_nas.clip_report import SUMMARY_COLUMNS, FrameCollector, summarize, write_csv
from lumipet_tune.config import TRACKER_KEYS, TuneConfig, Video  # TRACKER_KEYS 재노출 (R1)
from lumipet_tune.presence import Presence
from lumipet_tune.scoring import VideoScore, score_video
from lumipet_tune.thresholds import identity_thresholds

__all__ = ["TRACKER_KEYS", "RunConflictError", "Runner", "load_runs", "reset_tracker",
           "settings_hash", "split_settings", "write_tracker_yaml"]

VIDEO_START = datetime(2000, 1, 1)
RATIO_KEY = "identity_threshold_ratio"
HEAD_COLUMNS = ["run_id", "stage", "run_order", "video", "split", "cat", "settings_hash"]
SCORE_COLUMNS = [f.name for f in dataclasses.fields(VideoScore)]
TAIL_COLUMNS = ["sec", "weights_md5", "db_md5", "presence_hash", "git_commit", "timestamp"]
STR_COLUMNS = {c: str for c in ["run_id", "stage", "video", "split", "cat", "settings_hash",
                                "weights_md5", "db_md5", "presence_hash", "git_commit", "timestamp"]}
_MISSING = object()


class RunConflictError(ValueError):
    """같은 (run_id, video) 가 다른 설정 해시로 이미 기록돼 있다."""


def split_settings(settings: dict) -> tuple[dict, dict, float | None]:
    """설정 → (Config 키, 트래커 키, identity_threshold_ratio)."""
    cfg_part = {k: v for k, v in settings.items() if k not in TRACKER_KEYS and k != RATIO_KEY}
    trk = {k: v for k, v in settings.items() if k in TRACKER_KEYS}
    return cfg_part, trk, settings.get(RATIO_KEY)


def write_tracker_yaml(base: Path, overrides: dict, dest: Path) -> Path:
    """기본 트래커 yaml 에 overrides 만 덮어써 dest 에 쓴다."""
    with open(base, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    data.update(overrides)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    return dest


def reset_tracker(yolo) -> None:
    """ultralytics 가 persist=True 로 기존 트래커를 재사용하지 못하게 예측기를 비운다."""
    yolo.reset_callbacks()
    yolo.predictor = None


def settings_hash(settings: dict) -> str:
    blob = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def load_runs(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=STR_COLUMNS)


def _md5(path: Any) -> str:
    try:
        return calculate_md5(path)
    except (OSError, TypeError):
        return ""


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
            cwd=Path(__file__).parent, timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _expand_fixed(fixed: dict) -> dict:
    out = {k: v for k, v in fixed.items() if not k.startswith("gap_")}
    if "min_bbox" in out:
        out["min_bbox_width"] = out["min_bbox_height"] = out.pop("min_bbox")
    return out


class Runner:
    def __init__(self, reid, tune_cfg: TuneConfig, out_dir: Path, predictor_factory=None) -> None:
        self.reid = reid
        self.tune_cfg = tune_cfg
        self.out_dir = Path(out_dir)
        self.predictor_factory = predictor_factory or ReIdPredictor
        self.runs_path = self.out_dir / "runs.csv"
        self._meta: dict[str, str] | None = None

    # ------------------------------------------------------------------ 메타

    def _static_meta(self) -> dict[str, str]:
        if self._meta is None:
            cfg = self.reid.cfg
            weights = [_md5(getattr(cfg, k, None)) for k in ("detector_weights", "extractor_weights")]
            self._meta = {
                "weights_md5": ",".join(w for w in weights if w),
                "db_md5": _md5(getattr(cfg, "db_path", None)),
                "git_commit": _git_commit(),
            }
        return self._meta

    # ------------------------------------------------------------------ 실행

    def run(self, run_id: str, stage: str, settings: dict, videos: list[Video],
            presences: dict[str, Presence], run_order: int) -> list[dict]:
        """영상마다 한 행. 이미 기록된 (run_id, video, 같은 해시) 는 건너뛰고 읽어서 돌려준다."""
        h = settings_hash(settings)
        done = self._existing(run_id)
        for v in videos:
            if v.path in done and done[v.path]["settings_hash"] != h:
                raise RunConflictError(
                    f"{run_id} / {v.path}: 기록된 설정 해시 {done[v.path]['settings_hash']} "
                    f"와 현재 {h} 가 다릅니다")

        eff = {**_expand_fixed(self.tune_cfg.fixed), **settings}
        cfg_part, trk, ratio = split_settings(eff)
        if ratio is None:
            ratio = self.tune_cfg.fixed.get(RATIO_KEY)

        rows: list[dict] = []
        saved: dict[str, Any] = {}
        try:
            for v in videos:
                if v.path in done:
                    rows.append(done[v.path])
                    continue
                if not saved:
                    self._apply_cfg(cfg_part, trk, h, saved)
                rows.append(self._run_video(run_id, stage, settings, h, ratio, v,
                                            presences[v.path], run_order))
        finally:
            for k, old in saved.items():
                if old is _MISSING:
                    delattr(self.reid.cfg, k)
                else:
                    setattr(self.reid.cfg, k, old)
        return rows

    def _apply_cfg(self, cfg_part: dict, trk: dict, h: str, saved: dict) -> None:
        cfg = self.reid.cfg
        values = dict(cfg_part)
        values.update(show=False, save=False)
        if trk:
            base = get_cfg_path(values.get("tracker", cfg.tracker))
            values["tracker"] = str(write_tracker_yaml(
                base, trk, self.out_dir / "trackers" / f"{h}.yaml"))
        for k, val in values.items():
            saved[k] = getattr(cfg, k, _MISSING)
            setattr(cfg, k, val)

    def _run_video(self, run_id, stage, settings, h, ratio, v: Video, pres: Presence,
                   run_order: int) -> dict:
        reid = self.reid
        t0 = time.monotonic()
        reset_tracker(reid.detector.model)
        reid.pipeline.predictor = self.predictor_factory(
            reid.detector, reid.extractor, reid.matcher, reid.cfg)
        if ratio is not None:  # 예측기가 DB 값을 넣은 뒤에 덮어써야 한다
            reid.matcher.set_identity_thresholds(identity_thresholds(
                reid.extractor.store, reid.extractor.cfg.model_name,
                reid.extractor.quality_inspector, ratio))
        collector = FrameCollector(pres.fps, VIDEO_START)
        reid.predict(source=v.path, save_path=None, on_frame=collector)
        summary = summarize(collector.rows, VIDEO_START)
        score = score_video(collector.rows, summary, pres, v.cat)
        sec = round(time.monotonic() - t0, 3)

        sum_dir = self.out_dir / "summaries" / run_id
        sum_dir.mkdir(parents=True, exist_ok=True)
        write_csv(sum_dir / f"{Path(v.path).stem}.csv", SUMMARY_COLUMNS, summary)
        meta = self._static_meta()
        row = {"run_id": run_id, "stage": stage, "run_order": run_order, "video": v.path,
               "split": v.split, "cat": v.cat, "settings_hash": h, **settings,
               **dataclasses.asdict(score), "sec": sec,
               "weights_md5": meta["weights_md5"], "db_md5": meta["db_md5"],
               "presence_hash": pres.settings_hash, "git_commit": meta["git_commit"],
               "timestamp": datetime.now().isoformat(timespec="seconds")}
        self._append(row, list(settings))
        return row

    # ------------------------------------------------------------------ runs.csv

    def _existing(self, run_id: str) -> dict[str, dict]:
        if not self.runs_path.exists():
            return {}
        df = load_runs(self.runs_path)
        df = df[df["run_id"] == run_id]
        return {r["video"]: r for r in df.to_dict("records")}

    def _append(self, row: dict, setting_keys: list[str]) -> None:
        self.runs_path.parent.mkdir(parents=True, exist_ok=True)
        header: list[str] | None = None
        if self.runs_path.exists():
            with open(self.runs_path, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), None)
        if header is None:
            columns = HEAD_COLUMNS + setting_keys + SCORE_COLUMNS + TAIL_COLUMNS
            self._write(self.runs_path, "w", columns, row, header=True)
            return
        new = [k for k in setting_keys if k not in header]
        if new:  # 설정 열이 늘면 합집합 머리글로 파일을 다시 쓴다
            at = header.index(SCORE_COLUMNS[0])
            columns = header[:at] + new + header[at:]
            old = pd.read_csv(self.runs_path, dtype=str, keep_default_na=False)
            old = old.reindex(columns=columns, fill_value="")
            old.to_csv(self.runs_path, index=False)
            header = columns
        self._write(self.runs_path, "a", header, row, header=False)

    @staticmethod
    def _write(path: Path, mode: str, columns: list[str], row: dict, header: bool) -> None:
        with open(path, mode, newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=columns, restval="")
            if header:
                w.writeheader()
            w.writerow(row)
