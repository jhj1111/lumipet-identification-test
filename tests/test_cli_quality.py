import sys
import pytest
from lumipet.cli import main
from lumipet.models.extractor.embedding import EmbeddingStore
from lumipet.core.quality import SuitabilityReport, StatusLevel

def test_cli_list_with_suitability(tmp_path, monkeypatch, caplog):
    db_file = tmp_path / "test.db"
    store = EmbeddingStore(str(db_file))
    
    report = SuitabilityReport(
        label="Nabi",
        sample_count=3,
        total_score=88.0,
        quality_avg=85.0,
        quality_score_weighted=25.5,
        detect_score=17.5,
        consistency_score=25.0,
        diversity_score=20.0,
        status_level=StatusLevel.EXCELLENT,
        recommendations=["최적 등록 상태입니다."]
    )
    store.save_identity_profile(report)
    store.close()
    
    monkeypatch.setattr(sys, "argv", ["lumipet", "list", f"db_path={db_file}"])
    
    import logging
    with caplog.at_level(logging.INFO):
        main()
        
    assert "Nabi" in caplog.text
    assert "88.0" in caplog.text or "EXCELLENT" in caplog.text

def test_cli_inspect_label(tmp_path, monkeypatch, caplog):
    db_file = tmp_path / "test.db"
    store = EmbeddingStore(str(db_file))
    
    report = SuitabilityReport(
        label="Lulu",
        sample_count=2,
        total_score=62.0,
        quality_avg=70.0,
        quality_score_weighted=21.0,
        detect_score=16.0,
        consistency_score=20.0,
        diversity_score=10.0,
        status_level=StatusLevel.WARN,
        recommendations=["시점 편향: 측면 사진을 추가해 주세요."]
    )
    store.save_identity_profile(report)
    store.close()
    
    monkeypatch.setattr(sys, "argv", ["lumipet", "inspect", "label=Lulu", f"db_path={db_file}"])
    
    import logging
    with caplog.at_level(logging.INFO):
        main()
        
    assert "Lulu" in caplog.text
    assert "시점 편향" in caplog.text
    assert "WARN" in caplog.text
