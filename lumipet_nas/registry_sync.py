"""registry 변경 → 임베딩 DB 반영.

정책
- cascade   : 사진 폴더와 DB를 같이 맞춘다 (추가 · 삭제 · 변경 · 이동 모두 반영)
- no_action : 추가 · 변경만 등록한다. 사진이 지워지거나 옮겨져도 DB는 그대로 둔다

ReID 의 등록 · 삭제 · 이동은 멱등하다. 원장 기록 전에 죽어도 다음 사이클이 같은 연산을
다시 하고 같은 결과를 얻는다.
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from lumipet_nas.ledger import Ledger, RegistryDiff, RegistryRow
from lumipet_nas.scanner import FileEntry, registry_label

LOGGER = logging.getLogger("lumipet_nas")


@dataclass
class SyncResult:
    registered: int = 0
    rejected: int = 0
    duplicate: int = 0
    deleted: int = 0
    moved: int = 0
    held_deletes: int = 0
    changed_db: bool = False


class RegistrySync:
    def __init__(self, reid: Any, ledger: Ledger, db_name: str, policy: str,
                 max_delete_ratio: float, guard_min_count: int) -> None:
        self.reid = reid
        self.ledger = ledger
        self.db_name = db_name
        self.policy = policy
        self.max_delete_ratio = max_delete_ratio
        self.guard_min_count = guard_min_count

    @property
    def cascade(self) -> bool:
        return self.policy == "cascade"

    def apply(self, diff: RegistryDiff, force_delete: bool = False) -> SyncResult:
        res = SyncResult()
        to_register: List[Tuple[FileEntry, str]] = []

        for row, entry in diff.moved:
            self._apply_move(row, entry, res)

        self._apply_deletes(diff.deleted, force_delete, res)

        for row, entry, new_hash in diff.changed:
            if self.cascade and row.status == "registered":
                if self.reid.delete_image(row.raw_path):
                    res.changed_db = True
            to_register.append((entry, new_hash))

        to_register.extend(diff.added)
        self._register(to_register, res)
        return res

    # ------------------------------------------------------------------

    def _apply_move(self, row: RegistryRow, entry: FileEntry, res: SyncResult) -> None:
        label = registry_label(entry.key)
        if label is None:
            # 라벨 폴더 밖으로 나간 사진은 삭제와 같다.
            self._warn_root(entry)
            self._delete_row(row, res)
            return
        if not self.cascade:
            self.ledger.registry_remove(self.db_name, row.key)
            self.ledger.registry_set(self.db_name, entry.key, entry.raw_path, label, row.hash, "duplicate",
                                     entry.size, entry.mtime)
            return
        if row.status == "registered" and self.reid.move_image(row.raw_path, entry.raw_path, label):
            res.moved += 1
            res.changed_db = True
        self.ledger.registry_remove(self.db_name, row.key)
        self.ledger.registry_set(self.db_name, entry.key, entry.raw_path, label, row.hash, row.status,
                                 entry.size, entry.mtime)

    def _apply_deletes(self, rows: List[RegistryRow], force_delete: bool, res: SyncResult) -> None:
        registered = [r for r in rows if r.status == "registered"]
        total = self.ledger.registry_count(self.db_name)
        if (self.cascade and not force_delete and registered and total >= self.guard_min_count
                and len(registered) / total > self.max_delete_ratio):
            res.held_deletes = len(registered)
            LOGGER.warning(
                f"Holding {len(registered)}/{total} registry deletions (> {self.max_delete_ratio:.0%}). "
                f"If intended, run `lumipet-nas once --force-delete`."
            )
            rows = [r for r in rows if r.status != "registered"]
        for row in rows:
            self._delete_row(row, res)

    def _delete_row(self, row: RegistryRow, res: SyncResult) -> None:
        if self.cascade and row.status == "registered":
            if self.reid.delete_image(row.raw_path):
                res.deleted += 1
                res.changed_db = True
        self.ledger.registry_remove(self.db_name, row.key)

    def _register(self, items: List[Tuple[FileEntry, str]], res: SyncResult) -> None:
        by_label: Dict[str, List[Tuple[FileEntry, str]]] = {}
        for entry, h in items:
            label = registry_label(entry.key)
            if label is None:
                self._warn_root(entry)
                self.ledger.registry_set(self.db_name, entry.key, entry.raw_path, None, h, "ignored",
                                         entry.size, entry.mtime)
                continue
            by_label.setdefault(label, []).append((entry, h))

        for label, group in by_label.items():
            status = self.reid.register_files([(e.raw_path, label) for e, _ in group])
            for entry, h in group:
                st = status.get(entry.raw_path, "error")
                if st == "error":
                    continue   # 기록하지 않는다. 다음 사이클에 다시 시도한다.
                if st == "duplicate":
                    LOGGER.warning(f"Same photo already registered under another path: {entry.key}")
                self.ledger.registry_set(self.db_name, entry.key, entry.raw_path, label, h, st,
                                         entry.size, entry.mtime)
                if st == "registered":
                    res.registered += 1
                    res.changed_db = True
                elif st == "rejected":
                    res.rejected += 1
                else:
                    res.duplicate += 1

    @staticmethod
    def _warn_root(entry: FileEntry) -> None:
        LOGGER.warning(f"Ignoring photo outside a cat folder (put it under registry/<name>/): {entry.key}")
