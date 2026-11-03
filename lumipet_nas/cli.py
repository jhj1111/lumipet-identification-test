"""lumipet-nas 명령.

  lumipet-nas run                     상시 실행 (systemd 서비스용)
  lumipet-nas once [--force-delete]   한 사이클만 실행하고 종료 (시험 · 강제 삭제 반영)
  lumipet-nas status                  영상 처리 현황 (모델을 올리지 않는다)
  lumipet-nas retry                   failed 영상을 다시 대기열로
  lumipet-nas reprocess PATTERN|--all 처리한 영상을 다시 분석 (설정 변경 후, 결과는 덮어씀)
"""

import argparse
import logging
import signal
import sys
import threading
from typing import Any, Callable, List, Optional

from lumipet_nas.ledger import Ledger
from lumipet_nas.service import Service, acquire_lock, ledger_path
from lumipet_nas.settings import Settings, load_settings

LOGGER = logging.getLogger("lumipet_nas")


def make_reid_factory(settings: Settings) -> Callable[[], Any]:
    """lumipet 설정을 읽어 로컬 DB 경로를 정하고 ReID 를 만드는 함수. 모델은 첫 사용 때 올라온다."""

    def factory():
        from lumipet import ReID
        from lumipet.core.config import Config
        from lumipet.utils import get_cfg_path

        cfg = Config.load(get_cfg_path(settings.lumipet.config), args=[])
        db_path = settings.local_db_path(cfg.extractor_weights)
        overrides = {"video_fourcc": settings.output.fourcc, **settings.lumipet.overrides}
        return ReID(cfg, db_path=str(db_path), **overrides)

    return factory


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lumipet-nas", description="NAS 감시 · 자동 Re-ID 서비스")
    p.add_argument("--config", help="기본 설정 위에 겹칠 YAML (기본: LUMIPET_NAS_CONFIG)")
    p.add_argument("--env-file", default=".env", help="덮어쓰기 .env 파일 (기본: .env)")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="상시 실행")
    once = sub.add_parser("once", help="한 사이클만 실행")
    once.add_argument("--force-delete", action="store_true", help="대량 삭제 가드를 무시하고 cascade 삭제 반영")
    sub.add_parser("status", help="처리 현황")
    sub.add_parser("retry", help="failed 영상을 다시 대기열로")
    rep = sub.add_parser("reprocess", help="처리한 영상을 다시 분석 (설정 변경 후). 결과는 같은 이름으로 덮어씀")
    rep.add_argument("pattern", nargs="?", help='clips_dir 기준 상대경로 glob. 예: "P4_*/2026-11-02/*"')
    rep.add_argument("--all", action="store_true", help="모든 영상")
    return p


def _status(settings: Settings) -> int:
    ledger = Ledger(ledger_path(settings), max_attempts=settings.clips.max_attempts)
    counts = ledger.status_counts()
    order = ["pending", "processing", "outbox", "done", "failed", "gone"]
    print("clips: " + ", ".join(f"{k}={counts.get(k, 0)}" for k in order))
    for clip in ledger.clips_by_status("failed"):
        print(f"  failed: {clip.key} (attempts={clip.attempts}) {clip.last_error}")
    ledger.close()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = load_settings(args.config, env_file=args.env_file)

    if args.command == "status":
        return _status(settings)

    if args.command == "reprocess":
        if not args.all and not args.pattern:
            print("reprocess: give a PATTERN or --all", file=sys.stderr)
            raise SystemExit(2)
        ledger = Ledger(ledger_path(settings), max_attempts=settings.clips.max_attempts)
        n = ledger.requeue(None if args.all else args.pattern)
        ledger.close()
        print(f"re-queued {n} clip(s). lumipet 설정(config.yaml)을 바꿨다면 실행 중인 서비스를 재시작하세요.")
        return 0

    if args.command == "retry":
        ledger = Ledger(ledger_path(settings), max_attempts=settings.clips.max_attempts)
        print(f"re-queued {ledger.retry_failed()} failed clip(s)")
        ledger.close()
        return 0

    lock = acquire_lock(settings.local.state_dir / "lumipet-nas.lock")
    try:
        service = Service(settings, make_reid_factory(settings))
        service.startup()
        if args.command == "once":
            res = service.run_cycle(force_delete=args.force_delete)
            print(f"health={res['health']} sync={res['sync']} clip={res['clip']} pending={res['pending']}")
            return 0

        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        service.run_forever(stop)
        return 0
    finally:
        lock.close()


if __name__ == "__main__":
    sys.exit(main())
