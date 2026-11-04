"""로컬 임베딩 DB ↔ NAS 사본.

SQLite 는 네트워크 파일시스템에서 잠금을 믿을 수 없다. 실제로 NAS 위 파일을 백업 대상으로
열자 잠금 획득이 계속 실패해 backup 이 무한 재시도에 빠졌다. 그래서 NAS 쪽은 SQLite 로
절대 열지 않는다. 로컬에서 백업 API로 일관된 스냅숏을 만들고, 그 바이트를 NAS 의 임시
파일로 복사한 뒤 os.replace 로 한 번에 바꿔 넣는다. NAS 에서 보이는 파일은 항상 완성본이다.
"""

import os
import shutil
import sqlite3
from pathlib import Path


def push(local_db: Path, nas_db: Path) -> None:
    """local_db 의 스냅숏으로 nas_db 를 원자 교체한다. 실패하면 기존 사본은 그대로다."""
    local_db, nas_db = Path(local_db), Path(nas_db)
    nas_db.parent.mkdir(parents=True, exist_ok=True)
    snapshot = local_db.with_name(f".{local_db.name}.snapshot")
    tmp = nas_db.with_name(f".{nas_db.name}.tmp")
    try:
        src = sqlite3.connect(str(local_db))
        dst = sqlite3.connect(str(snapshot))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        shutil.copyfile(snapshot, tmp)
        os.replace(tmp, nas_db)
    finally:
        for leftover in (snapshot, tmp):
            if leftover.exists():
                leftover.unlink()


def restore_if_missing(local_db: Path, nas_db: Path) -> bool:
    """로컬 DB가 없고 NAS 사본이 있으면 복사해 온다 (PC 교체 · 디스크 초기화 대비)."""
    local_db, nas_db = Path(local_db), Path(nas_db)
    if local_db.exists() or not nas_db.exists():
        return False
    local_db.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_db.with_name(f".{local_db.name}.tmp")
    shutil.copy2(nas_db, tmp)
    os.replace(tmp, local_db)
    return True
