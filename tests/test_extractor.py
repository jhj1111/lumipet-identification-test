import timm
import torch

from reid.core.config import Config
from reid.models.extractor.mega_descriptor.model import MegaDesExtractorModel

# Swin-Tiny 기반 소형 백본. 대형 L-384 대신 사용해 테스트를 가볍게 유지한다.
TINY_MODEL = "hf-hub:BVRA/MegaDescriptor-T-224"


def _tiny_cfg(tmp_path):
    """저장소를 오염시키지 않는 임시 경로 기반 설정."""
    cfg = Config()
    cfg.model_name = TINY_MODEL
    cfg.extractor_weights = str(tmp_path / "missing.pth")  # 존재하지 않음 = pretrained 백본 사용
    cfg.db_path = str(tmp_path / "test.db")
    cfg.device = "cpu"
    return cfg


def test_extractor_uses_provided_cfg_instance(tmp_path):
    """생성자에 넘긴 cfg 인스턴스를 그대로 보관해야 한다 (전역 싱글턴 재조회 금지)."""
    cfg = _tiny_cfg(tmp_path)
    model = MegaDesExtractorModel(model_name=TINY_MODEL, cfg=cfg)
    assert model.cfg is cfg


def test_embedding_size_matches_backbone_output_dim(tmp_path):
    """embedding_size는 백본의 실제 출력 차원이어야 한다 (하드코딩 금지)."""
    cfg = _tiny_cfg(tmp_path)
    model = MegaDesExtractorModel(model_name=TINY_MODEL, cfg=cfg)

    reference = timm.create_model(TINY_MODEL, pretrained=True, num_classes=0)
    imgsz = reference.default_cfg["input_size"][1]
    reference.eval()
    with torch.no_grad():
        expected_dim = reference(torch.zeros(1, 3, imgsz, imgsz)).shape[1]

    assert model.embedding_size == expected_dim


def test_build_extractor_ignores_legacy_extractor_type(tmp_path):
    """레거시 extractor_type 값이 남아 있어도 무시하고 단일 구현을 반환해야 한다."""
    from reid.container import build_extractor

    cfg = _tiny_cfg(tmp_path)
    cfg.extractor_type = "wildlife"  # 하위호환: 구 설정 파일에 남아 있는 값
    model = build_extractor(cfg)
    assert isinstance(model, MegaDesExtractorModel)


def test_extractor_flow():
    import os
    import shutil
    import numpy as np
    from reid.core.config import get_config
    from reid.container import build_extractor
    from reid.models.extractor.mega_descriptor.train import MegaDesExtractorTrainer

    print("Testing MegaDesExtractorModel initialization...")
    cfg = get_config()
    cfg.model_name = TINY_MODEL
    cfg.extractor_weights = "weights/test_extractor_weights.pth"
    cfg.db_path = "embeddings/test_db.npz"
    cfg.dataset_path = "datasets/mini_dataset"
    cfg.epochs = 1
    cfg.batch_size = 2
    cfg.device = "cpu"  # enforce CPU testing for stability

    # 1. Initialize model
    model = build_extractor(cfg)
    assert isinstance(model, MegaDesExtractorModel)
    assert model.embedding_size > 0
    print(f"Success! Model embedding size is {model.embedding_size}")

    # 2. Extract features check
    dummy_img = np.zeros((384, 384, 3), dtype=np.uint8)
    emb = model.predict(dummy_img)
    assert emb.shape[0] == model.embedding_size
    print(f"Success! Predict feature shape: {emb.shape}")

    # 3. Train check
    print("Testing 1 epoch training with ArcFaceLoss...")
    for cat_name in ["cat1", "cat2"]:
        dummy_dir = os.path.join(cfg.dataset_path, cat_name)
        os.makedirs(dummy_dir, exist_ok=True)
        for i in range(4):
            dummy_img_path = os.path.join(dummy_dir, f"img_{i}.jpg")
            if not os.path.exists(dummy_img_path):
                import cv2
                cv2.imwrite(dummy_img_path, np.zeros((100, 100, 3), dtype=np.uint8))

    trainer = model._get_trainer()
    assert isinstance(trainer, MegaDesExtractorTrainer)
    trainer.train()
    assert os.path.exists(cfg.extractor_weights)
    print("Success! Checkpoint saved.")

    # Clean up test outputs
    if os.path.exists(cfg.extractor_weights):
        os.remove(cfg.extractor_weights)
    if os.path.exists(cfg.db_path):
        os.remove(cfg.db_path)
    if os.path.exists("datasets/mini_dataset"):
        shutil.rmtree("datasets/mini_dataset")
    db_db_path = cfg.db_path.replace(".npz", ".db")
    if os.path.exists(db_db_path):
        os.remove(db_db_path)
    print("All tests passed successfully!")
