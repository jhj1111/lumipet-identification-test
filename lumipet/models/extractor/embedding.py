import json
import sqlite3
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any
import numpy as np

from lumipet.core.quality import SuitabilityReport, StatusLevel
from lumipet.utils.logger import LOGGER


class EmbeddingStore:
    """
    Manages loading, saving, and querying embeddings and suitability profiles.
    Stored as an SQLite database with schema versioning.
    """
    SQL_CREATE_IDENTITY_PROFILES = """
        CREATE TABLE IF NOT EXISTS identity_profiles (
            label TEXT PRIMARY KEY,
            sample_count INTEGER NOT NULL DEFAULT 0,
            total_score REAL DEFAULT 0.0,
            quality_avg REAL DEFAULT 0.0,
            consistency_score REAL DEFAULT 0.0,
            diversity_score REAL DEFAULT 0.0,
            status_level TEXT NOT NULL DEFAULT 'UNCHECKED',
            recommendations TEXT,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            threshold REAL DEFAULT NULL
        );
    """

    SQL_CREATE_TABLE = """
        CREATE TABLE IF NOT EXISTS embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT NOT NULL,
            embedding BLOB NOT NULL,
            image_path TEXT,
            image_hash TEXT UNIQUE,
            model_name TEXT NOT NULL,
            blur_score REAL DEFAULT NULL,
            crop_w INTEGER DEFAULT NULL,
            crop_h INTEGER DEFAULT NULL,
            aspect_ratio REAL DEFAULT NULL,
            det_conf REAL DEFAULT NULL,
            quality_score REAL DEFAULT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (label) REFERENCES identity_profiles(label)
                ON UPDATE CASCADE
                ON DELETE CASCADE
        );
    """
    SQL_CREATE_INDEX_LABEL = "CREATE INDEX IF NOT EXISTS idx_embeddings_label ON embeddings(label);"
    SQL_CREATE_INDEX_HASH = "CREATE INDEX IF NOT EXISTS idx_embeddings_hash ON embeddings(image_hash);"

    SQL_INSERT_EMBEDDING = """
        INSERT INTO embeddings (
            label, embedding, image_path, image_hash, model_name,
            blur_score, crop_w, crop_h, aspect_ratio, det_conf, quality_score
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    SQL_INSERT_IGNORE_EMBEDDING = """
        INSERT OR IGNORE INTO embeddings (
            label, embedding, image_path, image_hash, model_name,
            blur_score, crop_w, crop_h, aspect_ratio, det_conf, quality_score
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    SQL_SELECT_DIFF_MODELS = "SELECT DISTINCT model_name FROM embeddings WHERE model_name != ?"
    SQL_SELECT_ALL_BY_MODEL = "SELECT embedding, label FROM embeddings WHERE model_name = ?"
    SQL_SELECT_ALL = "SELECT embedding, label FROM embeddings"
    SQL_SELECT_LABEL_COUNTS = "SELECT label, COUNT(id) FROM embeddings GROUP BY label"
    SQL_DELETE_BY_LABEL = "DELETE FROM embeddings WHERE label = ?"
    SQL_SELECT_LABEL_BY_PATH = "SELECT label FROM embeddings WHERE image_path = ? LIMIT 1"
    SQL_DELETE_BY_PATH = "DELETE FROM embeddings WHERE image_path = ?"
    SQL_MOVE_BY_PATH = "UPDATE embeddings SET label = ?, image_path = ? WHERE image_path = ?"
    SQL_DELETE_ALL = "DELETE FROM embeddings"

    # Profile SQLs
    SQL_UPSERT_PROFILE = """
        INSERT INTO identity_profiles (
            label, sample_count, total_score, quality_avg, consistency_score,
            diversity_score, status_level, recommendations, updated_at, threshold
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?)
        ON CONFLICT(label) DO UPDATE SET
            sample_count = excluded.sample_count,
            total_score = excluded.total_score,
            quality_avg = excluded.quality_avg,
            consistency_score = excluded.consistency_score,
            diversity_score = excluded.diversity_score,
            status_level = excluded.status_level,
            recommendations = excluded.recommendations,
            updated_at = CURRENT_TIMESTAMP,
            threshold = excluded.threshold
    """
    SQL_SELECT_PROFILE_BY_LABEL = "SELECT * FROM identity_profiles WHERE label = ?"
    SQL_SELECT_ALL_PROFILES = "SELECT * FROM identity_profiles"
    SQL_SELECT_THRESHOLDS = (
        "SELECT label, threshold FROM identity_profiles WHERE threshold IS NOT NULL"
    )
    SQL_DELETE_PROFILE_BY_LABEL = "DELETE FROM identity_profiles WHERE label = ?"

    def __init__(self, db_path: str = "embeddings/db.db"):
        path = Path(db_path)
        if path.suffix == ".npz":
            path = path.with_suffix(".db")

        self.db_path = path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.create_tables()
        self._migrate_schema()

    def create_tables(self):
        """Create tables and indexes if they do not exist."""
        cursor = self.conn.cursor()
        cursor.execute(self.SQL_CREATE_IDENTITY_PROFILES)
        cursor.execute(self.SQL_CREATE_TABLE)
        cursor.execute(self.SQL_CREATE_INDEX_LABEL)
        cursor.execute(self.SQL_CREATE_INDEX_HASH)
        self.conn.commit()

    def _migrate_schema(self):
        """Check and migrate legacy embeddings schema to support quality metadata."""
        cursor = self.conn.cursor()

        # 개체별 매칭 임계값. 기존 DB 에는 없으므로 뒤에 덧붙인다.
        cursor.execute("PRAGMA table_info(identity_profiles)")
        profile_cols = {row[1] for row in cursor.fetchall()}
        if profile_cols and "threshold" not in profile_cols:
            cursor.execute("ALTER TABLE identity_profiles ADD COLUMN threshold REAL DEFAULT NULL")
            self.conn.commit()
            LOGGER.debug("Migrated identity_profiles table schema with per-identity threshold.")

        cursor.execute("PRAGMA table_info(embeddings)")
        existing_cols = {row[1] for row in cursor.fetchall()}

        new_columns = {
            "blur_score": "REAL DEFAULT NULL",
            "crop_w": "INTEGER DEFAULT NULL",
            "crop_h": "INTEGER DEFAULT NULL",
            "aspect_ratio": "REAL DEFAULT NULL",
            "det_conf": "REAL DEFAULT NULL",
            "quality_score": "REAL DEFAULT NULL"
        }

        migrated = False
        for col_name, col_def in new_columns.items():
            if col_name not in existing_cols:
                cursor.execute(f"ALTER TABLE embeddings ADD COLUMN {col_name} {col_def}")
                migrated = True

        if migrated:
            self.conn.commit()
            LOGGER.debug("Migrated embeddings table schema with quality metadata columns.")

    def close(self):
        """Close connection."""
        if hasattr(self, "conn") and self.conn:
            self.conn.close()

    def add(
        self,
        embedding: np.ndarray,
        label: str,
        image_path: Optional[str] = None,
        image_hash: Optional[str] = None,
        model_name: str = "",
        quality_meta: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add a single embedding and metadata to the store."""
        if embedding.ndim == 2:
            embedding = embedding.flatten()
        embedding_bytes = embedding.astype(np.float32).tobytes()

        q = quality_meta or {}
        blur_score = q.get("blur_score")
        crop_w = q.get("crop_w")
        crop_h = q.get("crop_h")
        aspect_ratio = q.get("aspect_ratio")
        det_conf = q.get("det_conf")
        quality_score = q.get("quality_score")

        cursor = self.conn.cursor()
        try:
            cursor.execute(
                "INSERT OR IGNORE INTO identity_profiles (label, status_level) VALUES (?, 'UNCHECKED')",
                (label,)
            )
            cursor.execute(
                self.SQL_INSERT_EMBEDDING,
                (
                    label, embedding_bytes, image_path, image_hash, model_name,
                    blur_score, crop_w, crop_h, aspect_ratio, det_conf, quality_score
                )
            )
            self.conn.commit()
        except sqlite3.IntegrityError:
            # Duplicate hash silently ignored
            pass

    def add_batch(
        self,
        embeddings: np.ndarray,
        labels: List[str],
        image_paths: List[str],
        image_hashes: List[str],
        model_name: str,
        quality_metas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """Insert multiple embeddings and metadata in a single transaction."""
        cursor = self.conn.cursor()
        data = []
        unique_labels = list(dict.fromkeys(labels))
        for u_label in unique_labels:
            cursor.execute(
                "INSERT OR IGNORE INTO identity_profiles (label, status_level) VALUES (?, 'UNCHECKED')",
                (u_label,)
            )

        for i in range(len(labels)):
            emb = embeddings[i]
            if emb.ndim == 2:
                emb = emb.flatten()
            embedding_bytes = emb.astype(np.float32).tobytes()

            q = quality_metas[i] if quality_metas and i < len(quality_metas) else {}
            blur_score = q.get("blur_score")
            crop_w = q.get("crop_w")
            crop_h = q.get("crop_h")
            aspect_ratio = q.get("aspect_ratio")
            det_conf = q.get("det_conf")
            quality_score = q.get("quality_score")

            data.append((
                labels[i], embedding_bytes, image_paths[i], image_hashes[i], model_name,
                blur_score, crop_w, crop_h, aspect_ratio, det_conf, quality_score
            ))

        try:
            cursor.executemany(self.SQL_INSERT_IGNORE_EMBEDDING, data)
            self.conn.commit()
        except Exception as e:
            self.conn.rollback()
            LOGGER.error(f"SQLite transaction failed in add_batch: {e}")
            raise e

    def save_identity_profile(self, report: SuitabilityReport) -> None:
        """Insert or replace suitability profile for a given label."""
        recs_json = json.dumps(report.recommendations, ensure_ascii=False)
        status_val = report.status_level.value if isinstance(report.status_level, StatusLevel) else str(report.status_level)

        cursor = self.conn.cursor()
        cursor.execute(
            self.SQL_UPSERT_PROFILE,
            (
                report.label,
                report.sample_count,
                report.total_score,
                report.quality_avg,
                report.consistency_score,
                report.diversity_score,
                status_val,
                recs_json,
                report.threshold
            )
        )
        self.conn.commit()
        LOGGER.debug(f"Saved identity profile for '{report.label}': Score={report.total_score} [{status_val}]")

    def get_identity_profile(self, label: str) -> Optional[SuitabilityReport]:
        """Load suitability profile for label. If non-existent, return an UNCHECKED report."""
        cursor = self.conn.cursor()
        cursor.execute(self.SQL_SELECT_PROFILE_BY_LABEL, (label,))
        row = cursor.fetchone()

        if not row:
            # Count existing samples to populate UNCHECKED report
            cursor.execute("SELECT COUNT(id) FROM embeddings WHERE label = ?", (label,))
            count_row = cursor.fetchone()
            sample_count = count_row[0] if count_row else 0

            return SuitabilityReport(
                label=label,
                sample_count=sample_count,
                total_score=0.0,
                quality_avg=0.0,
                quality_score_weighted=0.0,
                detect_score=0.0,
                consistency_score=0.0,
                diversity_score=0.0,
                status_level=StatusLevel.UNCHECKED,
                recommendations=["미검사 상태: 'lumipet inspect' 명령어를 통해 적합성 진단을 수행할 수 있습니다."]
            )

        # row: (label, sample_count, total_score, quality_avg, consistency_score,
        #       diversity_score, status_level, recommendations, updated_at, threshold)
        recs = json.loads(row[7]) if row[7] else []
        try:
            status_enum = StatusLevel(row[6])
        except ValueError:
            status_enum = StatusLevel.UNCHECKED

        q_avg = row[3] or 0.0
        s_weighted = round((q_avg / 100.0) * 30.0, 1)

        return SuitabilityReport(
            label=row[0],
            sample_count=row[1],
            total_score=row[2],
            quality_avg=q_avg,
            quality_score_weighted=s_weighted,
            detect_score=18.0,
            consistency_score=row[4],
            diversity_score=row[5],
            status_level=status_enum,
            recommendations=recs,
            threshold=row[9] if len(row) > 9 else None
        )

    def list_identity_profiles(self) -> Dict[str, SuitabilityReport]:
        """Return all identity profiles as a dictionary mapping label to SuitabilityReport."""
        cursor = self.conn.cursor()
        cursor.execute(self.SQL_SELECT_ALL_PROFILES)
        rows = cursor.fetchall()
        profiles = {}
        for row in rows:
            recs = json.loads(row[7]) if row[7] else []
            try:
                status_enum = StatusLevel(row[6])
            except ValueError:
                status_enum = StatusLevel.UNCHECKED

            q_avg = row[3] or 0.0
            s_weighted = round((q_avg / 100.0) * 30.0, 1)

            profiles[row[0]] = SuitabilityReport(
                label=row[0],
                sample_count=row[1],
                total_score=row[2],
                quality_avg=q_avg,
                quality_score_weighted=s_weighted,
                detect_score=18.0,
                consistency_score=row[4],
                diversity_score=row[5],
                status_level=status_enum,
                recommendations=recs,
                threshold=row[9] if len(row) > 9 else None
            )
        return profiles

    def get_identity_thresholds(self) -> Dict[str, float]:
        """개체별 매칭 임계값. 값이 없는 개체는 빠지고, 매처가 전역 임계값으로 되돌아간다."""
        cursor = self.conn.cursor()
        cursor.execute(self.SQL_SELECT_THRESHOLDS)
        return {row[0]: float(row[1]) for row in cursor.fetchall()}

    def get_all(self, model_name: Optional[str] = None) -> Tuple[np.ndarray, List[str]]:
        """Return all embeddings and labels matching model_name."""
        cursor = self.conn.cursor()
        if model_name:
            cursor.execute(self.SQL_SELECT_DIFF_MODELS, (model_name,))
            diff_models = [row[0] for row in cursor.fetchall()]
            if diff_models:
                LOGGER.warning(
                    f"Database contains embeddings from different model(s): {diff_models}. "
                    f"Please run 'lumipet migrate' to regenerate features."
                )

            cursor.execute(self.SQL_SELECT_ALL_BY_MODEL, (model_name,))
        else:
            cursor.execute(self.SQL_SELECT_ALL)

        rows = cursor.fetchall()
        if not rows:
            return np.empty((0, 0), dtype=np.float32), []

        embeddings_list = []
        labels = []
        for row in rows:
            emb_arr = np.frombuffer(row[0], dtype=np.float32)
            embeddings_list.append(emb_arr)
            labels.append(row[1])

        return np.vstack(embeddings_list), labels

    def list_labels(self) -> Dict[str, int]:
        """Return label counts."""
        cursor = self.conn.cursor()
        cursor.execute(self.SQL_SELECT_LABEL_COUNTS)
        return {row[0]: row[1] for row in cursor.fetchall()}

    def delete_label(self, label: str) -> int:
        """Delete entries matching label and its identity profile."""
        cursor = self.conn.cursor()
        cursor.execute(self.SQL_DELETE_BY_LABEL, (label,))
        deleted_count = cursor.rowcount
        cursor.execute(self.SQL_DELETE_PROFILE_BY_LABEL, (label,))
        self.conn.commit()
        LOGGER.info(f"Deleted label '{label}' ({deleted_count} embeddings and profile).")
        return deleted_count

    def has_image_path(self, path: str) -> bool:
        """image_path 가 같은 행이 있는가."""
        cursor = self.conn.cursor()
        cursor.execute(self.SQL_SELECT_LABEL_BY_PATH, (path,))
        return cursor.fetchone() is not None

    def delete_by_image_path(self, path: str) -> Optional[str]:
        """사진 한 장의 임베딩을 지운다. 지운 행의 라벨, 없으면 None.

        프로필은 건드리지 않는다. 재평가는 호출자(ReID.refresh_profile)의 몫이다.
        """
        cursor = self.conn.cursor()
        cursor.execute(self.SQL_SELECT_LABEL_BY_PATH, (path,))
        row = cursor.fetchone()
        if row is None:
            return None
        cursor.execute(self.SQL_DELETE_BY_PATH, (path,))
        self.conn.commit()
        return row[0]

    def move_image(self, old_path: str, new_path: str, new_label: str) -> Optional[str]:
        """사진의 경로와 라벨만 바꾼다(재추출 없음). 이전 라벨, 없으면 None."""
        cursor = self.conn.cursor()
        cursor.execute(self.SQL_SELECT_LABEL_BY_PATH, (old_path,))
        row = cursor.fetchone()
        if row is None:
            return None
        # embeddings.label 은 identity_profiles(label) 외래키다. add() 와 같은 방식으로 자리를 만든다.
        cursor.execute(
            "INSERT OR IGNORE INTO identity_profiles (label, status_level) VALUES (?, 'UNCHECKED')",
            (new_label,),
        )
        cursor.execute(self.SQL_MOVE_BY_PATH, (new_label, new_path, old_path))
        self.conn.commit()
        return row[0]

    def clear(self) -> None:
        """Clear all embeddings and profiles."""
        cursor = self.conn.cursor()
        cursor.execute(self.SQL_DELETE_ALL)
        cursor.execute("DELETE FROM identity_profiles")
        self.conn.commit()
        LOGGER.info("Cleared all embeddings and identity profiles from database.")
