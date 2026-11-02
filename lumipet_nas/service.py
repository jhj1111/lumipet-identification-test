"""감시 서비스 사이클.

한 사이클: 헬스체크 → registry 동기화 → outbox 재이동 → 영상 큐 갱신 → 영상 1개 처리.
registry 를 영상보다 먼저 처리해 새로 등록한 고양이가 다음 영상에 바로 반영되게 한다.
"""

import fcntl
import logging
import threading
import time
from pathlib import Path
from typing import IO, Any, Callable, Dict, Optional

from lumipet_nas import db_mirror, health
from lumipet_nas.clip_processor import ClipProcessor
from lumipet_nas.ledger import Ledger
from lumipet_nas.registry_sync import RegistrySync
from lumipet_nas.scanner import ScanError, scan_tree
from lumipet_nas.settings import Settings

LOGGER = logging.getLogger("lumipet_nas")


def acquire_lock(path: Path) -> IO:
    """단일 실행 잠금. 이미 다른 프로세스가 잡고 있으면 RuntimeError."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise RuntimeError(f"lumipet-nas is already running (lock: {path})")
    return fh


def ledger_path(settings: Settings) -> Path:
    return Path(settings.local.state_dir) / "ledger.db"


class Service:
    def __init__(self, settings: Settings, reid_factory: Callable[[], Any],
                 health_fn: Callable[[Settings], health.HealthResult] = health.check,
                 clock: Callable[[], float] = time.time) -> None:
        self.settings = settings
        self.reid_factory = reid_factory
        self.health_fn = health_fn
        self.clock = clock
        self.ledger = Ledger(ledger_path(settings), max_attempts=settings.clips.max_attempts)
        self.monitor = health.HealthMonitor(settings.health.warn_after_failures)
        self.reid: Optional[Any] = None
        self.processor: Optional[ClipProcessor] = None
        self._push_pending = False

    # ------------------------------------------------------------------

    @property
    def local_db(self) -> Path:
        return Path(self.reid.cfg.db_path)

    @property
    def nas_db(self) -> Path:
        return Path(self.settings.nas.embeddings_dir) / self.local_db.name

    @property
    def db_name(self) -> str:
        return self.local_db.stem

    def startup(self) -> None:
        if self.settings.lumipet.require_gpu:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("GPU is required (lumipet.require_gpu=true) but CUDA is not available. "
                                   "Check `nvidia-smi`, or set LUMIPET_NAS_LUMIPET__REQUIRE_GPU=false.")
        self.reid = self.reid_factory()
        self.processor = ClipProcessor(self.reid, self.settings, self.ledger)
        try:
            if db_mirror.restore_if_missing(self.local_db, self.nas_db):
                LOGGER.info(f"Restored local embedding DB from NAS copy: {self.nas_db}")
        except OSError as err:
            LOGGER.warning(f"Could not restore DB from NAS ({err}); registry will be re-registered")
        # 직전 실행이 복사 전에 끝났을 수 있다. 첫 정상 사이클에서 한 번 맞춰 둔다.
        self._push_pending = self.local_db.exists()
        for key in self.ledger.reset_inflight():
            LOGGER.warning(f"Clip was in progress at last shutdown; re-queued: {key}")
            self.processor.discard_outbox(key)

    def run_cycle(self, force_delete: bool = False) -> Dict[str, Any]:
        result: Dict[str, Any] = {"health": False, "sync": None, "clip": None, "pending": 0}
        status = self.health_fn(self.settings)
        self.monitor.observe(status)
        if not status.ok:
            result["pending"] = self.ledger.status_counts().get("pending", 0)
            return result
        result["health"] = True

        result["sync"] = self._sync_registry(force_delete)
        self._push_db_if_needed()
        self.processor.flush_outbox()
        self._enqueue_clips()

        clip = self.ledger.next_clip()
        if clip is not None:
            result["clip"] = self.processor.process(clip)
        result["pending"] = self.ledger.status_counts().get("pending", 0)
        return result

    def run_forever(self, stop: threading.Event) -> None:
        LOGGER.info("lumipet-nas started")
        while not stop.is_set():
            res = self.run_cycle()
            busy = res["health"] and res["clip"] not in (None, "skipped") and res["pending"] > 0
            if not busy:
                stop.wait(self.settings.scan.interval_s)
        LOGGER.info("lumipet-nas stopped")

    # ------------------------------------------------------------------

    def _sync_registry(self, force_delete: bool):
        s = self.settings
        try:
            entries = scan_tree(s.nas.registry_dir, s.registry.image_extensions, s.scan.ignore)
        except ScanError as err:
            LOGGER.warning(f"Registry scan failed; skipping sync this cycle: {err}")
            return None
        stable = self.ledger.stable("registry", entries, s.scan.stable_s, self.clock())
        stable_keys = {e.key for e in stable}
        unstable = {e.key for e in entries if e.key not in stable_keys}

        from lumipet.utils import calculate_md5
        diff = self.ledger.registry_diff(self.db_name, stable, calculate_md5, unstable=unstable)
        if unstable and diff.deleted:
            # 이름 변경 · 이동 직후엔 새 경로가 아직 안정화 전이다. 지금 삭제하면 이동을 놓치고
            # 삭제 후 재등록이 된다. 새 파일이 자리 잡을 때까지 삭제를 미룬다.
            LOGGER.info(f"Postponing {len(diff.deleted)} registry deletion(s) until "
                        f"{len(unstable)} new file(s) settle")
            diff.deleted = []
        sync = RegistrySync(self.reid, self.ledger, self.db_name, s.registry.sync_policy,
                            s.registry.max_delete_ratio, s.registry.guard_min_count)
        res = sync.apply(diff, force_delete=force_delete)
        if res.changed_db:
            LOGGER.info(f"Registry synced: {res}")
            self.reid.reload()
            self._push_pending = True
        return res

    def _push_db_if_needed(self) -> None:
        if not self._push_pending:
            return
        try:
            db_mirror.push(self.local_db, self.nas_db)
            self._push_pending = False
        except OSError as err:
            LOGGER.warning(f"Could not copy embedding DB to NAS (will retry): {err}")

    def _enqueue_clips(self) -> None:
        s = self.settings
        try:
            entries = scan_tree(s.nas.clips_dir, s.clips.extensions, s.scan.ignore,
                                include=s.clips.include, exclude=s.clips.exclude)
        except ScanError as err:
            LOGGER.warning(f"Clip scan failed; skipping enqueue this cycle: {err}")
            return
        added = self.ledger.enqueue_clips(self.ledger.stable("clips", entries, s.scan.stable_s, self.clock()))
        if added:
            LOGGER.info(f"Queued {added} new clip(s)")
