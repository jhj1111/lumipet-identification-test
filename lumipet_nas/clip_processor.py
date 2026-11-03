"""영상 1개 처리: predict → 로컬 outbox 에 결과 4종 → NAS results 로 이동.

NAS 로 보낼 때는 파일마다 대상 폴더의 임시 이름으로 복사한 뒤 os.replace 로 바꿔 넣는다.
_meta.json 을 마지막에 옮기므로, meta 가 보이면 그 결과 세트는 완성본이다.
옮기다 실패하면 outbox 상태로 남기고 다음 사이클에 이어서 옮긴다.
"""

import logging
import os
import shutil
import time
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, List, Optional

import cv2

from lumipet_nas.clip_report import (FRAME_COLUMNS, SUMMARY_COLUMNS, FrameCollector, summarize, write_csv,
                                     write_meta, write_timeline)
from lumipet_nas.ledger import ClipRow, Ledger
from lumipet_nas.naming import output_dir, output_stem, parse_clip_time, unique_stem
from lumipet_nas.settings import Settings

LOGGER = logging.getLogger("lumipet_nas")


class ClipProcessor:
    def __init__(self, reid: Any, settings: Settings, ledger: Ledger) -> None:
        self.reid = reid
        self.settings = settings
        self.ledger = ledger

    # ------------------------------------------------------------------
    # 경로
    # ------------------------------------------------------------------

    @property
    def outbox_root(self) -> Path:
        return Path(self.settings.local.state_dir) / "outbox"

    def _outbox_dir(self, key: str) -> Path:
        return output_dir(self.outbox_root, key)

    def _dest_dir(self, key: str) -> Path:
        return output_dir(self.settings.nas.results_dir, key)

    def _names(self, stem: str) -> List[str]:
        """결과 파일명. 옮기는 순서이기도 하다 — meta 가 마지막(완료 표시)."""
        return [f"{stem}.{self.settings.output.ext}", f"{stem}.csv", f"{stem}_frames.csv",
                f"{stem}_timeline.txt", f"{stem}_meta.json"]

    # ------------------------------------------------------------------
    # 처리
    # ------------------------------------------------------------------

    def process(self, clip: ClipRow) -> str:
        """영상 하나를 처리하고 원장의 최종 상태를 돌려준다."""
        if not os.path.exists(clip.raw_path):
            self.ledger.mark_clip(clip.key, "gone")
            LOGGER.info(f"Clip disappeared before processing: {clip.key}")
            return "gone"

        free_gb = shutil.disk_usage(self.settings.local.state_dir).free / 1e9 \
            if Path(self.settings.local.state_dir).exists() else float("inf")
        if free_gb < self.settings.local.min_free_gb:
            self.ledger.mark_clip(clip.key, "pending")
            LOGGER.warning(f"Low local disk ({free_gb:.1f} GB < {self.settings.local.min_free_gb} GB); "
                           f"skipping {clip.key}")
            return "skipped"

        info = self._probe(clip.raw_path)
        if info is None:
            return self._retry(clip.key, "cannot open video or no frames")
        fps, width, height, n_frames = info

        video_start, time_source = parse_clip_time(clip.key, self.settings.clips.name_patterns, clip.mtime)
        stem = clip.output_stem or unique_stem(self._dest_dir(clip.key), output_stem(video_start))
        self.ledger.mark_clip(clip.key, "processing", output_stem=stem)

        outbox = self._outbox_dir(clip.key)
        outbox.mkdir(parents=True, exist_ok=True)
        self._remove_outbox_files(outbox, stem)
        video_name, summary_name, frames_name, timeline_name, meta_name = self._names(stem)

        collector = FrameCollector(fps=fps, video_start=video_start)
        started = time.time()
        try:
            self.reid.predict(source=clip.raw_path, save_path=str(outbox / video_name), on_frame=collector)
        except Exception as err:   # noqa: BLE001 — 어떤 실패든 이 영상만 재시도하고 서비스는 계속 돈다
            self._release_gpu_on_oom(err)
            self._remove_outbox_files(outbox, stem)
            return self._retry(clip.key, f"{type(err).__name__}: {err}")
        finished = time.time()

        write_csv(outbox / frames_name, FRAME_COLUMNS, collector.rows)
        summary = summarize(collector.rows, video_start)
        write_csv(outbox / summary_name, SUMMARY_COLUMNS, summary)
        write_timeline(outbox / timeline_name, summary, stem=stem, source_name=PurePosixPath(clip.key).name,
                       video_start=video_start, duration_s=n_frames / fps if fps > 0 else 0.0)
        write_meta(outbox / meta_name, self._meta(clip, stem, time_source, video_start, fps, width, height,
                                                  n_frames, collector.frames, started, finished))
        self.ledger.mark_clip(clip.key, "outbox")
        return self._flush(clip.key, stem)

    def flush_outbox(self) -> int:
        """outbox 상태 영상들의 결과를 NAS 로 마저 옮긴다. 완료한 영상 수."""
        done = 0
        for clip in self.ledger.clips_by_status("outbox"):
            if clip.output_stem and self._flush(clip.key, clip.output_stem) == "done":
                done += 1
        return done

    def discard_outbox(self, key: str) -> None:
        """비정상 종료로 남은 이 영상의 outbox 파일을 지운다."""
        clip = self.ledger.get_clip(key)
        if clip is not None and clip.output_stem:
            self._remove_outbox_files(self._outbox_dir(key), clip.output_stem)

    # ------------------------------------------------------------------

    def _flush(self, key: str, stem: str) -> str:
        outbox, dest = self._outbox_dir(key), self._dest_dir(key)
        try:
            dest.mkdir(parents=True, exist_ok=True)
            for name in self._names(stem):
                src, dst = outbox / name, dest / name
                if not src.exists():
                    if dst.exists():
                        continue   # 이전 시도에서 이미 옮겼다
                    LOGGER.error(f"Result file missing in outbox and on NAS: {src}; reprocessing {key}")
                    return self._retry(key, f"missing result file {name}")
                tmp = dest / f".{name}.tmp"
                try:
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dst)
                finally:
                    if tmp.exists():
                        tmp.unlink()
                src.unlink()
        except OSError as err:
            LOGGER.warning(f"Could not move results to NAS for {key} (will retry): {err}")
            return "outbox"
        self.ledger.mark_clip(key, "done")
        LOGGER.info(f"Clip done: {key} -> {dest / self._names(stem)[0]}")
        return "done"

    def _retry(self, key: str, error: str) -> str:
        self.ledger.mark_clip(key, "retry", error=error)
        status = self.ledger.get_clip(key).status
        log = LOGGER.error if status == "failed" else LOGGER.warning
        log(f"Clip {key} failed ({error}); now {status}")
        return status

    @staticmethod
    def _probe(path: str) -> Optional[tuple]:
        cap = cv2.VideoCapture(path)
        try:
            if not cap.isOpened():
                return None
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n_frames <= 0:
                return None
            return (float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), n_frames)
        finally:
            cap.release()

    @staticmethod
    def _release_gpu_on_oom(err: Exception) -> None:
        try:
            import torch
        except ImportError:
            return
        if isinstance(err, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()

    def _remove_outbox_files(self, outbox: Path, stem: str) -> None:
        for name in self._names(stem):
            (outbox / name).unlink(missing_ok=True)

    def _meta(self, clip: ClipRow, stem: str, time_source: str, video_start: datetime, fps: float, width: int,
              height: int, n_frames: int, processed: int, started: float, finished: float) -> dict:
        import lumipet

        cfg = self.reid.cfg
        try:
            labels = [s.label for s in self.reid.identities()]
        except Exception:   # noqa: BLE001 — 메타 보조 정보다. 실패해도 결과는 쓴다
            labels = []
        return {
            "source": clip.raw_path,
            "source_rel": str(PurePosixPath(clip.key)),
            "output_stem": stem,
            "time_source": time_source,
            "video_start": video_start.isoformat(),
            "fps": fps,
            "width": width,
            "height": height,
            "n_frames": n_frames,
            "processed_frames": processed,
            "extractor_weights": getattr(cfg, "extractor_weights", None),
            "detector_weights": getattr(cfg, "detector_weights", None),
            "db_path": getattr(cfg, "db_path", None),
            "registered_labels": labels,
            "thresholds": {k: getattr(cfg, k, None) for k in
                           ("threshold", "threshold_candidate", "threshold_lock", "threshold_hysteresis")},
            "matcher": {k: getattr(cfg, k, None) for k in
                        ("matcher_type", "matcher_index_type", "k", "faiss_nlist", "faiss_nprobe",
                         "faiss_hnsw_m", "faiss_min_ivf_vectors", "identity_threshold_ratio")},
            "device": str(getattr(cfg, "device", "")),
            "lumipet_version": getattr(lumipet, "__version__", None),
            "started_at": datetime.fromtimestamp(started).astimezone().isoformat(timespec="seconds"),
            "finished_at": datetime.fromtimestamp(finished).astimezone().isoformat(timespec="seconds"),
            "elapsed_s": round(finished - started, 2),
        }
