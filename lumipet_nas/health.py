"""NAS 헬스체크.

CIFS 에서 NAS 가 응답하지 않으면 파일 접근이 커널 수준에서 수십 초~수 분 멈춘다.
그래서 파일시스템을 건드리기 전에 TCP 445 연결부터 짧은 타임아웃으로 확인한다.
x-systemd.automount 설정이라 연결 전에는 autofs 만 걸려 있다. NAS 가 응답할 때만
마운트 지점에 접근해 실제 CIFS 마운트를 깨운다.
"""

import logging
import os
import re
import socket
from dataclasses import dataclass
from typing import Callable, Dict, List

from lumipet_nas.settings import Settings

LOGGER = logging.getLogger("lumipet_nas")


@dataclass
class HealthResult:
    ok: bool
    reason: str


def _read_mounts(mounts_file: str) -> Dict[str, List[str]]:
    """마운트 지점 → 파일시스템 종류 목록. /proc/mounts 의 8진 이스케이프(\\040 등)를 푼다."""
    table: Dict[str, List[str]] = {}
    with open(mounts_file, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                target = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), parts[1])
                table.setdefault(target, []).append(parts[2])
    return table


def _missing_cifs(settings: Settings, mounts_file: str) -> List[str]:
    table = _read_mounts(mounts_file)
    return [str(m) for m in settings.nas.mount_points if "cifs" not in table.get(str(m), [])]


def check(settings: Settings, mounts_file: str = "/proc/mounts",
          connect: Callable = socket.create_connection,
          trigger: Callable[[str], object] = os.listdir) -> HealthResult:
    nas = settings.nas
    try:
        connect((nas.host, nas.port), timeout=nas.probe_timeout_s).close()
    except OSError as err:
        return HealthResult(False, f"tcp {nas.host}:{nas.port}: {err}")

    missing = _missing_cifs(settings, mounts_file)
    if missing:
        for mount_point in missing:
            try:
                trigger(mount_point)
            except OSError:
                pass
        missing = _missing_cifs(settings, mounts_file)
        if missing:
            return HealthResult(False, f"mount: not a CIFS mount: {', '.join(missing)}")

    for d in (nas.registry_dir, nas.results_dir, nas.clips_dir):
        if not os.path.isdir(d):
            return HealthResult(False, f"dir: missing {d}")
    return HealthResult(True, "ok")


class HealthMonitor:
    """연속 실패 횟수를 세어 warn_after 번째부터 경고, 회복 시 한 번 알린다."""

    def __init__(self, warn_after: int) -> None:
        self.warn_after = warn_after
        self.failures = 0

    def observe(self, result: HealthResult) -> None:
        if result.ok:
            if self.failures >= self.warn_after:
                LOGGER.info(f"NAS recovered after {self.failures} failed checks")
            self.failures = 0
            return
        self.failures += 1
        if self.failures >= self.warn_after:
            LOGGER.warning(f"NAS unreachable ({self.failures} consecutive checks): {result.reason}")
        else:
            LOGGER.debug(f"NAS check failed: {result.reason}")
