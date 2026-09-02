import sqlite3
import numpy as np
import pytest
from pathlib import Path
from lumipet.models.extractor.embedding import EmbeddingStore
from lumipet.core.quality import SuitabilityReport, StatusLevel

def test_embedding_store_schema_migration(tmp_path):
    db_file = tmp_path / "test_store.db"
    store = EmbeddingStore(str(db_file))
    
    # Verify tables created
    cursor = store.conn.cursor()
    cursor.execute("PRAGMA table_info(embeddings)")
    cols = {row[1] for row in cursor.fetchall()}
    
    for expected_col in ["blur_score", "crop_w", "crop_h", "aspect_ratio", "det_conf", "quality_score"]:
        assert expected_col in cols
        
    cursor.execute("PRAGMA table_info(identity_profiles)")
    prof_cols = {row[1] for row in cursor.fetchall()}
    assert "label" in prof_cols
    assert "total_score" in prof_cols
    assert "status_level" in prof_cols
    store.close()

def test_save_and_get_identity_profile(tmp_path):
    db_file = tmp_path / "test_store.db"
    store = EmbeddingStore(str(db_file))
    
    report = SuitabilityReport(
        label="Nabi",
        sample_count=4,
        total_score=82.5,
        quality_avg=78.0,
        quality_score_weighted=23.4,
        detect_score=19.1,
        consistency_score=25.0,
        diversity_score=20.0,
        status_level=StatusLevel.GOOD,
        recommendations=["시점 편향: 측면 사진을 추가해 주세요."]
    )
    
    store.save_identity_profile(report)
    
    loaded = store.get_identity_profile("Nabi")
    assert loaded is not None
    assert loaded.label == "Nabi"
    assert loaded.total_score == 82.5
    assert loaded.status_level == StatusLevel.GOOD
    assert len(loaded.recommendations) == 1
    
    # Check non-existent label returns UNCHECKED
    unchecked = store.get_identity_profile("UnknownCat")
    assert unchecked is not None
    assert unchecked.status_level == StatusLevel.UNCHECKED
    store.close()

def test_add_batch_with_quality_metadata(tmp_path):
    db_file = tmp_path / "test_store.db"
    store = EmbeddingStore(str(db_file))
    
    embs = np.random.randn(2, 128).astype(np.float32)
    labels = ["Nabi", "Nabi"]
    paths = ["/tmp/n1.jpg", "/tmp/n2.jpg"]
    hashes = ["h1", "h2"]
    metas = [
        {"blur_score": 45.0, "crop_w": 200, "crop_h": 250, "aspect_ratio": 0.8, "det_conf": 0.9, "quality_score": 80.0},
        {"blur_score": 55.0, "crop_w": 210, "crop_h": 260, "aspect_ratio": 0.81, "det_conf": 0.95, "quality_score": 85.0}
    ]
    
    store.add_batch(
        embeddings=embs,
        labels=labels,
        image_paths=paths,
        image_hashes=hashes,
        model_name="test_model",
        quality_metas=metas
    )
    
    cursor = store.conn.cursor()
    cursor.execute("SELECT blur_score, quality_score FROM embeddings WHERE label = 'Nabi'")
    rows = cursor.fetchall()
    assert len(rows) == 2
    assert rows[0][0] == 45.0
    assert rows[1][1] == 85.0
    store.close()
