"""폴더 트리 스캔.

CIFS 에서는 원격 변경 알림(inotify)을 받을 수 없으므로 주기적으로 트리를 훑는다.
key 는 NFC 로 정규화한 상대경로다. 맥은 한글 파일명을 NFD 로 보낼 수 있어서,
정규화하지 않으면 같은 고양이가 두 라벨로 갈린다. 파일을 여는 데는 raw_path 를 쓴다.
"""

import os
import unicodedata
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import List, Optional, Sequence


class ScanError(Exception):
    """스캔 루트를 읽지 못했다. 빈 목록으로 취급하면 '전부 삭제됨'으로 오판한다."""


@dataclass(frozen=True)
class FileEntry:
    key: str
    raw_path: str
    size: int
    mtime: float


def _ignored(name: str, ignore: Sequence[str]) -> bool:
    return any(fnmatch(name, pattern) for pattern in ignore)


def _selected(key: str, include: Sequence[str], exclude: Sequence[str]) -> bool:
    # fnmatch 의 * 는 / 도 넘으므로 "P4_*/**" 가 깊이와 무관하게 맞는다.
    return any(fnmatch(key, p) for p in include) and not any(fnmatch(key, p) for p in exclude)


def scan_tree(
    root: Path,
    extensions: List[str],
    ignore: List[str],
    include: Sequence[str] = ("**",),
    exclude: Sequence[str] = (),
) -> List[FileEntry]:
    """root 아래 파일 중 확장자 · ignore · include/exclude 를 통과한 것.

    루트나 하위 폴더를 읽다 실패하면 ScanError. 일부만 읽은 목록을 돌려주면
    호출자가 못 읽은 파일을 삭제로 오판한다.
    """
    root = Path(root)
    if not root.is_dir():
        raise ScanError(f"scan root is not a readable directory: {root}")

    exts = {e.lower().lstrip(".") for e in extensions}

    def fail(err: OSError) -> None:
        raise ScanError(f"failed to read {err.filename}: {err}") from err

    entries: List[FileEntry] = []
    try:
        for dirpath, dirnames, filenames in os.walk(root, onerror=fail):
            dirnames[:] = sorted(d for d in dirnames if not _ignored(d, ignore))
            for name in sorted(filenames):
                if _ignored(name, ignore) or name.rsplit(".", 1)[-1].lower() not in exts or "." not in name:
                    continue
                raw = os.path.join(dirpath, name)
                rel = os.path.relpath(raw, root).replace(os.sep, "/")
                key = unicodedata.normalize("NFC", rel)
                if not _selected(key, include, exclude):
                    continue
                try:
                    st = os.stat(raw)
                except FileNotFoundError:
                    continue   # walk 와 stat 사이에 지워졌다. 다음 스캔이 삭제로 처리한다.
                entries.append(FileEntry(key=key, raw_path=raw, size=st.st_size, mtime=st.st_mtime))
    except OSError as err:
        raise ScanError(f"scan failed under {root}: {err}") from err
    return entries


def registry_label(key: str) -> Optional[str]:
    """registry 의 라벨 = 첫 경로 요소. registry 바로 아래 파일이면 None."""
    parts = key.split("/")
    return parts[0] if len(parts) > 1 else None
