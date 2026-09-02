import timm
import torch

from lumipet.core.config import Config
from lumipet.models.extractor.mega_descriptor.model import MegaDesExtractorModel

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
    from lumipet.container import build_extractor

    cfg = _tiny_cfg(tmp_path)
    cfg.extractor_type = "wildlife"  # 하위호환: 구 설정 파일에 남아 있는 값
    model = build_extractor(cfg)
    assert isinstance(model, MegaDesExtractorModel)


def test_extractor_initializes_and_embeds(tmp_path, dummy_dataset):
    """모델 초기화와 임베딩 추출만 검증한다. 학습은 test_training_integration 이 다룬다."""
    import numpy as np

    from lumipet.container import build_extractor

    cfg = _tiny_cfg(tmp_path)
    cfg.dataset_path = str(dummy_dataset)

    model = build_extractor(cfg)
    assert isinstance(model, MegaDesExtractorModel)
    assert model.embedding_size > 0

    dummy_img = np.zeros((cfg.imgsz, cfg.imgsz, 3), dtype=np.uint8)
    emb = model.predict(dummy_img)
    assert emb.shape[0] == model.embedding_size
