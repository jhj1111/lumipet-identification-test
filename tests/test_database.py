import os
import tempfile
import sqlite3
import numpy as np
from lumipet.models.extractor.embedding import EmbeddingStore

def test_db_initialization():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        temp_db_path = f.name
    
    try:
        store = EmbeddingStore(temp_db_path)
        # Check connection is active and tables exist
        conn = sqlite3.connect(temp_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='embeddings';")
        row = cursor.fetchone()
        assert row is not None
        assert row[0] == "embeddings"
        conn.close()
    finally:
        if os.path.exists(temp_db_path):
            os.remove(temp_db_path)

def test_db_crud_operations():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        temp_db_path = f.name
        
    try:
        store = EmbeddingStore(temp_db_path)
        
        # 1. Test insertion and retrieval
        emb1 = np.ones((1, 128), dtype=np.float32)
        store.add(emb1, "Cheesecake", image_path="cat1.jpg", image_hash="hash1", model_name="test_model")
        
        embs, labels = store.get_all(model_name="test_model")
        assert embs.shape == (1, 128)
        assert labels == ["Cheesecake"]
        
        # 2. Test duplicate hash handling
        store.add(emb1, "Cheesecake", image_path="cat1.jpg", image_hash="hash1", model_name="test_model")
        # Should gracefully ignore insertion (duplicate hash) and total count remains 1
        embs, labels = store.get_all(model_name="test_model")
        assert len(labels) == 1
        
        # 3. Test list_labels
        emb2 = np.ones((1, 128), dtype=np.float32) * 2
        store.add(emb2, "Nabi", image_path="cat2.jpg", image_hash="hash2", model_name="test_model")
        counts = store.list_labels()
        assert counts == {"Cheesecake": 1, "Nabi": 1}
        
        # 4. Test delete_label
        deleted = store.delete_label("Cheesecake")
        assert deleted == 1
        counts_after = store.list_labels()
        assert "Cheesecake" not in counts_after
        
        # 5. Test clear
        store.clear()
        assert len(store.list_labels()) == 0
        
    finally:
        if os.path.exists(temp_db_path):
            os.remove(temp_db_path)

def test_extractor_model_batch_registration():
    from unittest.mock import MagicMock
    from lumipet.models.extractor.model import ExtractorModel
    from lumipet.core.config import Config
    
    cfg = Config()
    cfg.imgsz = 224
    cfg.batch_size = 2
    
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        temp_db_path = f.name
        
    cfg.db_path = temp_db_path
    
    # Mock original _load_model and _get_predictor
    class MockExtractorModel(ExtractorModel):
        def _load_model(self, model_path: str) -> None:
            self.model = MagicMock()
        def _get_trainer(self): pass
        def _get_validator(self): pass
        
    try:
        model = MockExtractorModel(db_path=temp_db_path, cfg=cfg)
        
        # Mock predictor batch inference
        mock_predictor = MagicMock()
        mock_predictor.predict_batch.side_effect = lambda im_list: np.ones((len(im_list), 128), dtype=np.float32)
        model._get_predictor = MagicMock(return_value=mock_predictor)
        
        # Create temp source directory for bulk registration
        with tempfile.TemporaryDirectory() as src_dir:
            nabi_dir = os.path.join(src_dir, "Nabi")
            os.makedirs(nabi_dir)
            
            # Write 3 valid test images
            import cv2
            for i in range(3):
                np.random.seed(i)
                img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
                cv2.imwrite(os.path.join(nabi_dir, f"img_{i}.jpg"), img)
                    
            # Setup dummy detector to bypass actual YOLO load
            class DummyBox:
                def __init__(self):
                    self.xyxy = [10, 10, 118, 118]
                    self.conf = 0.95
                def crop(self, im): return im[10:118, 10:118]
            class DummyRes:
                def __init__(self, im):
                    self.orig_img = im
                    self.boxes = [DummyBox()]
            class DummyDet:
                def predict(self, im): return DummyRes(im)
                
            model.detector = DummyDet()
            model.register(src_dir, label="Unknown")
            
        # Verify 3 embeddings were added to DB
        embs, labels = model.store.get_all(model_name=cfg.model_name)
        assert len(labels) == 3
        assert labels.count("Nabi") == 3
        assert embs.shape == (3, 128)
        
    finally:
        if os.path.exists(temp_db_path):
            os.remove(temp_db_path)

def test_cli_commands_integration():
    from unittest.mock import patch, MagicMock
    import sys
    from lumipet.cli import main
    
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        temp_db_path = f.name
        
    try:
        # 1. Test "list" mode
        test_args = ["lumipet", "list", f"db_path={temp_db_path}"]
        with patch.object(sys, "argv", test_args), patch("lumipet.utils.logger.LOGGER.info") as mock_logger:
            main()
            printed = "".join([str(call[0][0]) for call in mock_logger.call_args_list if call[0]])
            assert "Registered Cats Summary" in printed

        # 2. Test "delete" mode
        test_args_delete = ["lumipet", "delete", "label=Cheesecake", f"db_path={temp_db_path}"]
        with patch.object(sys, "argv", test_args_delete), patch("lumipet.utils.logger.LOGGER.info") as mock_logger:
            main()
            printed = "".join([str(call[0][0]) for call in mock_logger.call_args_list if call[0]])
            assert "Deleted" in printed
            
    finally:
        if os.path.exists(temp_db_path):
            os.remove(temp_db_path)


# --- 파일 단위 연산 (NAS registry cascade) ---------------------------------

def _seed_two(tmp_path):
    store = EmbeddingStore(str(tmp_path / "t.db"))
    store.add(np.full((1, 8), 1.0, dtype=np.float32), "A", image_path="a/1.jpg", image_hash="h1", model_name="m")
    store.add(np.full((1, 8), 2.0, dtype=np.float32), "B", image_path="b/2.jpg", image_hash="h2", model_name="m")
    return store


def test_delete_by_image_path_returns_label(tmp_path):
    store = _seed_two(tmp_path)
    assert store.delete_by_image_path("a/1.jpg") == "A"
    assert store.list_labels() == {"B": 1}
    assert store.delete_by_image_path("missing.jpg") is None


def test_move_image_updates_label_and_path(tmp_path):
    store = _seed_two(tmp_path)
    before, _ = store.get_all(model_name="m")
    assert store.move_image("a/1.jpg", "c/1.jpg", "C") == "A"
    assert store.has_image_path("c/1.jpg")
    assert not store.has_image_path("a/1.jpg")
    assert store.list_labels() == {"B": 1, "C": 1}
    after, labels = store.get_all(model_name="m")
    assert after[labels.index("C")].tolist() == before[0].tolist()
    assert store.move_image("nope.jpg", "x.jpg", "X") is None


def test_has_image_path(tmp_path):
    store = _seed_two(tmp_path)
    assert store.has_image_path("b/2.jpg")
    assert not store.has_image_path("z.jpg")
