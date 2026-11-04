"""처리 원장 (로컬 SQLite).

세 가지를 기록한다.
- seen     : 스캔에서 본 파일의 (size, mtime)과 그 값이 처음 관측된 시각. 안정화 판정용
- registry : DB(가중치명)별로 registry 사진을 어떻게 처리했는지. 모델을 바꾸면 새로 등록된다
- clips    : 영상 작업 큐. pending → processing → outbox → done (실패 시 retry → failed)

임베딩 DB와 이 원장은 다른 파일이라 한 트랜잭션으로 묶을 수 없다. 원장은 캐시이고,
DB 쪽 연산을 멱등하게 만들어 원장 기록 직전에 죽어도 다음 사이클이 같은 결과를 낸다.
여러 문장을 쓰는 연산은 원장 안에서 한 트랜잭션으로 묶는다.
"""

import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from lumipet_nas.scanner import FileEntry

SCHEMA = """
CREATE TABLE IF NOT EXISTS seen (
    scope TEXT NOT NULL, key TEXT NOT NULL, size INTEGER, mtime REAL, since REAL,
    PRIMARY KEY (scope, key)
);
CREATE TABLE IF NOT EXISTS registry (
    db_name TEXT NOT NULL, key TEXT NOT NULL, raw_path TEXT, label TEXT, hash TEXT,
    status TEXT NOT NULL, size INTEGER, mtime REAL,
    PRIMARY KEY (db_name, key)
);
CREATE TABLE IF NOT EXISTS clips (
    key TEXT PRIMARY KEY, raw_path TEXT, mtime REAL, status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, output_stem TEXT, updated_at REAL
);
CREATE INDEX IF NOT EXISTS idx_clips_status ON clips(status, mtime);
"""


@dataclass
class RegistryRow:
    key: str
    raw_path: str
    label: Optional[str]
    hash: Optional[str]
    status: str
    size: Optional[int] = None
    mtime: Optional[float] = None


@dataclass
class RegistryDiff:
    added: List[Tuple[FileEntry, str]] = field(default_factory=list)
    deleted: List[RegistryRow] = field(default_factory=list)
    changed: List[Tuple[RegistryRow, FileEntry, str]] = field(default_factory=list)
    moved: List[Tuple[RegistryRow, FileEntry]] = field(default_factory=list)

    def empty(self) -> bool:
        return not (self.added or self.deleted or self.changed or self.moved)


@dataclass
class ClipRow:
    key: str
    raw_path: str
    mtime: float
    status: str
    attempts: int
    last_error: Optional[str]
    output_stem: Optional[str]


class Ledger:
    def __init__(self, path: Path, max_attempts: int = 3) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # 자동 커밋 모드. 여러 문장은 _tx() 로 명시적으로 묶는다.
        self.conn = sqlite3.connect(str(path), isolation_level=None)
        self.conn.executescript(SCHEMA)
        self.max_attempts = max_attempts

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    # ------------------------------------------------------------------
    # 안정화
    # ------------------------------------------------------------------

    def stable(self, scope: str, entries: List[FileEntry], stable_s: float, now: float) -> List[FileEntry]:
        """(size, mtime)이 stable_s 이상 바뀌지 않은 항목. 사라진 key 는 잊는다."""
        ready: List[FileEntry] = []
        with self._tx() as c:
            known = {
                k: (s, m, t)
                for k, s, m, t in c.execute("SELECT key, size, mtime, since FROM seen WHERE scope=?", (scope,))
            }
            current = {e.key for e in entries}
            c.executemany(
                "DELETE FROM seen WHERE scope=? AND key=?",
                [(scope, k) for k in known if k not in current],
            )
            for e in entries:
                prev = known.get(e.key)
                if prev is None or (prev[0], prev[1]) != (e.size, e.mtime):
                    c.execute(
                        "INSERT OR REPLACE INTO seen (scope, key, size, mtime, since) VALUES (?,?,?,?,?)",
                        (scope, e.key, e.size, e.mtime, now),
                    )
                elif now - prev[2] >= stable_s:
                    ready.append(e)
        return ready

    # ------------------------------------------------------------------
    # registry
    # ------------------------------------------------------------------

    def _registry_rows(self, db_name: str) -> Dict[str, RegistryRow]:
        cur = self.conn.execute(
            "SELECT key, raw_path, label, hash, status, size, mtime FROM registry WHERE db_name=?", (db_name,)
        )
        return {r[0]: RegistryRow(*r) for r in cur}

    def registry_diff(self, db_name: str, entries: List[FileEntry], hasher: Callable[[str], str],
                      unstable: Iterable[str] = ()) -> RegistryDiff:
        """원장과 현재 스캔을 비교한다. 해시는 새 파일과 size/mtime 이 바뀐 파일만 읽는다.

        내용은 같고 mtime 만 바뀐 파일은 변경이 아니다. 새 size/mtime 을 기록해 다음엔 다시 읽지 않는다.
        같은 사이클에서 사라진 행과 새 파일의 해시가 같으면 이동으로 본다.
        unstable 의 key 는 존재하지만 아직 쓰는 중인 파일이다. 이번엔 '변화 없음'으로 둔다.
        """
        rows = self._registry_rows(db_name)
        diff = RegistryDiff()
        added: List[Tuple[FileEntry, str]] = []
        seen_keys = set(unstable)

        for e in entries:
            seen_keys.add(e.key)
            row = rows.get(e.key)
            if row is not None and (row.size, row.mtime) == (e.size, e.mtime):
                continue
            try:
                h = hasher(e.raw_path)
            except OSError:
                continue   # 이번엔 못 읽었다. 추가도 삭제도 아닌 '변화 없음'으로 두고 다음 사이클에 다시 본다.
            if row is None:
                added.append((e, h))
            elif row.hash == h:
                self.conn.execute(
                    "UPDATE registry SET size=?, mtime=?, raw_path=? WHERE db_name=? AND key=?",
                    (e.size, e.mtime, e.raw_path, db_name, e.key),
                )
            else:
                diff.changed.append((row, e, h))

        gone = [row for key, row in rows.items() if key not in seen_keys]
        gone_by_hash: Dict[str, List[RegistryRow]] = {}
        for row in gone:
            gone_by_hash.setdefault(row.hash, []).append(row)

        for e, h in added:
            candidates = gone_by_hash.get(h)
            if candidates:
                diff.moved.append((candidates.pop(0), e))
            else:
                diff.added.append((e, h))
        moved_keys = {row.key for row, _ in diff.moved}
        diff.deleted = [row for row in gone if row.key not in moved_keys]
        return diff

    def registry_set(self, db_name: str, key: str, raw_path: str, label: Optional[str], hash: Optional[str],
                     status: str, size: Optional[int] = None, mtime: Optional[float] = None) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO registry (db_name, key, raw_path, label, hash, status, size, mtime) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (db_name, key, raw_path, label, hash, status, size, mtime),
        )

    def registry_remove(self, db_name: str, key: str) -> None:
        self.conn.execute("DELETE FROM registry WHERE db_name=? AND key=?", (db_name, key))

    def registry_count(self, db_name: str, status: str = "registered") -> int:
        return self.conn.execute(
            "SELECT COUNT(*) FROM registry WHERE db_name=? AND status=?", (db_name, status)
        ).fetchone()[0]

    # ------------------------------------------------------------------
    # clips
    # ------------------------------------------------------------------

    _CLIP_COLS = "key, raw_path, mtime, status, attempts, last_error, output_stem"

    def enqueue_clips(self, entries: List[FileEntry]) -> int:
        """처음 보는 key 만 pending 으로 넣는다. 넣은 개수."""
        now = time.time()
        with self._tx() as c:
            before = c.total_changes
            c.executemany(
                "INSERT OR IGNORE INTO clips (key, raw_path, mtime, status, updated_at) VALUES (?,?,?,'pending',?)",
                [(e.key, e.raw_path, e.mtime, now) for e in entries],
            )
            return c.total_changes - before

    def next_clip(self) -> Optional[ClipRow]:
        """가장 오래된 pending 하나를 processing 으로 바꿔 꺼낸다 (조회와 갱신이 한 트랜잭션)."""
        with self._tx() as c:
            row = c.execute(
                f"SELECT {self._CLIP_COLS} FROM clips WHERE status='pending' ORDER BY mtime, key LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            c.execute("UPDATE clips SET status='processing', updated_at=? WHERE key=?", (time.time(), row[0]))
        clip = ClipRow(*row)
        clip.status = "processing"
        return clip

    def mark_clip(self, key: str, status: str, error: Optional[str] = None,
                  output_stem: Optional[str] = None) -> None:
        """상태를 바꾼다. "retry" 는 attempts 를 올리고 한도 미만이면 pending, 아니면 failed."""
        with self._tx() as c:
            if status == "retry":
                attempts = c.execute("SELECT attempts FROM clips WHERE key=?", (key,)).fetchone()[0] + 1
                status = "pending" if attempts < self.max_attempts else "failed"
                c.execute("UPDATE clips SET attempts=? WHERE key=?", (attempts, key))
            c.execute(
                "UPDATE clips SET status=?, last_error=COALESCE(?, last_error), "
                "output_stem=COALESCE(?, output_stem), updated_at=? WHERE key=?",
                (status, error, output_stem, time.time(), key),
            )

    def reset_inflight(self) -> List[str]:
        """processing 으로 남은 작업(비정상 종료)을 pending 으로 되돌린다."""
        with self._tx() as c:
            keys = [r[0] for r in c.execute("SELECT key FROM clips WHERE status='processing' ORDER BY key")]
            c.execute("UPDATE clips SET status='pending', updated_at=? WHERE status='processing'", (time.time(),))
        return keys

    def get_clip(self, key: str) -> Optional[ClipRow]:
        row = self.conn.execute(f"SELECT {self._CLIP_COLS} FROM clips WHERE key=?", (key,)).fetchone()
        return ClipRow(*row) if row else None

    def clips_by_status(self, status: str) -> List[ClipRow]:
        cur = self.conn.execute(
            f"SELECT {self._CLIP_COLS} FROM clips WHERE status=? ORDER BY mtime, key", (status,)
        )
        return [ClipRow(*r) for r in cur]

    def status_counts(self) -> Dict[str, int]:
        return dict(self.conn.execute("SELECT status, COUNT(*) FROM clips GROUP BY status"))

    def requeue(self, pattern: Optional[str]) -> int:
        """처리를 마친 영상을 다시 대기열로 (설정을 바꿔 다시 분석할 때).

        pattern 은 clips_dir 기준 상대경로 glob. None 이면 전체. 처리 중인 영상은 건드리지 않는다.
        output_stem 은 유지하므로 결과는 같은 이름으로 덮어써진다.
        """
        with self._tx() as c:
            keys = [k for (k,) in c.execute("SELECT key FROM clips WHERE status != 'processing'")
                    if pattern is None or fnmatch(k, pattern)]
            c.executemany(
                "UPDATE clips SET status='pending', attempts=0, last_error=NULL, updated_at=? WHERE key=?",
                [(time.time(), k) for k in keys],
            )
        return len(keys)

    def retry_failed(self) -> int:
        """failed 를 pending 으로 되돌리고 attempts 를 0 으로. 되돌린 개수."""
        cur = self.conn.execute(
            "UPDATE clips SET status='pending', attempts=0, updated_at=? WHERE status='failed'", (time.time(),)
        )
        return cur.rowcount
