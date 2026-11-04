"""원본 영상 경로 → 결과 경로 · 파일명."""

import re
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Iterable, List, Tuple

STEM_FORMAT = "%Y%m%d_%H%M%S"


def parse_clip_time(rel_path: str, patterns: List[str], mtime: float) -> Tuple[datetime, str]:
    """영상의 촬영 시각과 그 출처("pattern" | "mtime").

    patterns 를 순서대로 상대경로에 search 해 date · time 그룹을 읽는다. 그룹 안의 구분자
    (- _ . : 등)는 지우고 숫자만 쓴다 (2026-11-02 / 22-37-03 → 20261102223703).
    맞는 패턴이 없거나 날짜가 유효하지 않으면 파일 수정 시각을 쓴다.
    """
    for pattern in patterns:
        m = re.search(pattern, rel_path)
        if not m:
            continue
        try:
            digits = re.sub(r"\D", "", m["date"]) + re.sub(r"\D", "", m["time"])
            return datetime.strptime(digits, "%Y%m%d%H%M%S"), "pattern"
        except ValueError:
            continue
    return datetime.fromtimestamp(mtime), "mtime"


def output_stem(dt: datetime) -> str:
    return dt.strftime(STEM_FORMAT)


def output_dir(results_dir: Path, rel_path: str) -> Path:
    """결과 폴더. 원본의 상대 디렉터리 트리를 그대로 따른다."""
    return Path(results_dir).joinpath(*PurePosixPath(rel_path).parent.parts)


def unique_stem(directory: Path, stem: str, taken: Iterable[str] = ()) -> str:
    """directory 에 stem.* 이 이미 있거나 taken 에 있으면 _1, _2 … 를 붙인다."""
    taken = set(taken)

    def used(candidate: str) -> bool:
        return candidate in taken or (directory.is_dir() and any(directory.glob(f"{candidate}.*")))

    candidate, n = stem, 0
    while used(candidate):
        n += 1
        candidate = f"{stem}_{n}"
    return candidate
