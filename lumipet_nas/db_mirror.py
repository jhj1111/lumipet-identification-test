"""로컬 임베딩 DB ↔ NAS 사본.

SQLite 는 네트워크 파일시스템에서 잠금을 믿을 수 없으므로 서비스는 로컬 DB에 쓴다.
NAS 에는 SQLite 백업 API로 일관된 스냅숏을 같은 폴더의 임시 파일에 만든 뒤
os.replace 로 한 번에 바꿔 넣는다. NAS 에서 보이는 파일은 항상 완성본이다.
"""

import os
import shutil
import sqlite3
from pathlib import Path


def push(local_db: Path, nas_db: Path) -> None:
    """local_db 의 스냅숏으로 nas_db 를 원자 교체한다. 실패하면 기존 사본은 그대로다."""
    nas_db = Path(nas_db)
    nas_db.parent.mkdir(parents=True, exist_ok=True)
    tmp = nas_db.with_name(f".{nas_db.name}.tmp")
    try:
        src = sqlite3.connect(str(local_db))
        dst = sqlite3.connect(str(tmp))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        os.replace(tmp, nas_db)
    finally:
        if tmp.exists():
            tmp.unlink()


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
