import pytest
from pathlib import Path
from reid.core.config import Config, get_config

def test_new_config_defaults():
    cfg = Config()
    assert cfg.matcher_index_type == "flat"
    assert cfg.faiss_nlist == 32
    assert cfg.faiss_nprobe == 4
    assert cfg.faiss_hnsw_m == 32
    assert cfg.faiss_min_ivf_vectors == 100
    assert cfg.yolo_fp16 is False

def test_config_load_default_yaml():
    default_yaml = Path(__file__).parent.parent / "reid" / "cfg" / "default.yaml"
    cfg = Config.load(str(default_yaml))
    assert cfg.matcher_index_type == "flat"
    assert cfg.faiss_nlist == 32
    assert cfg.faiss_nprobe == 4
    assert cfg.faiss_hnsw_m == 32
    assert cfg.faiss_min_ivf_vectors == 100
    assert cfg.yolo_fp16 is False
    assert cfg.detector_weights == "weights/yolo26n.pt"

def test_config_properties():
    cfg = Config(use_onnx=True, use_tensorrt=False)
    assert cfg.onnx_detector.endswith("weights/yolo26n.onnx")
    assert cfg.onnx_extractor.endswith("weights/mega_descriptor.onnx")


def test_accelerated_paths_derive_from_weights():
    """가속 모델 경로는 별도 설정 없이 가중치 경로의 확장자만 바꿔 얻는다."""
    cfg = Config(
        detector_weights="weights/custom_det.pt",
        extractor_weights="weights/custom_ext.pth",
    )
    assert cfg.onnx_detector == "weights/custom_det.onnx"
    assert cfg.engine_detector == "weights/custom_det.engine"
    assert cfg.onnx_extractor == "weights/custom_ext.onnx"
    assert cfg.engine_extractor == "weights/custom_ext.engine"


def test_accelerated_path_overrides_are_removed():
    """확장자로 파생 가능하므로 경로 오버라이드 필드는 존재하지 않는다."""
    cfg = Config()
    for name in (
        "onnx_detector_path",
        "onnx_extractor_path",
        "engine_detector_path",
        "engine_extractor_path",
    ):
        assert not hasattr(cfg, name), f"{name} 는 삭제 대상이다"


def test_extractor_defaults_are_mega_descriptor():
    cfg = Config()
    assert cfg.extractor_type == "mega_descriptor"
    assert cfg.extractor_weights == "weights/mega_descriptor.pth"
    assert cfg.engine_extractor == "weights/mega_descriptor.engine"


def test_cli_list_parsing_splits_on_comma():
    """리스트 기본값 필드에 콤마 문자열을 주면 원소 타입으로 변환되어야 한다."""
    cfg = Config.load(yaml_path=None, args=["multi_scale_factors=0.9,1.0,1.1"])
    assert cfg.multi_scale_factors == [0.9, 1.0, 1.1]


def test_dataset_path_accepts_comma_separated_roots():
    cfg = Config.load(yaml_path=None, args=["dataset_path=datasets/a,datasets/b"])
    assert cfg.dataset_path == ["datasets/a", "datasets/b"]


def test_dataset_path_single_stays_string():
    cfg = Config.load(yaml_path=None, args=["dataset_path=datasets/a"])
    assert cfg.dataset_path == "datasets/a"


def test_training_defaults():
    cfg = Config()
    assert cfg.batch_size == 32
    assert cfg.lr == 5e-5
    assert cfg.weight_decay == 0.05
    assert cfg.arcface_margin == 0.35
    assert cfg.arcface_scale == 64.0
    assert cfg.amp is True and cfg.amp_dtype == "bf16"
    assert cfg.accumulation_steps == 1
    assert cfg.grad_checkpointing is True
    assert cfg.scheduler == "onecycle" and cfg.warmup_pct == 0.1
    assert cfg.patience == 5 and cfg.monitor == "openset_map"
    assert cfg.num_workers == 4
    assert cfg.resume == "" and cfg.reset_head is False
    assert cfg.min_images_per_id == 4 and cfg.pk_k == 4
    assert cfg.augment == "medium"
    assert cfg.openset_ratio == 0.1 and cfg.openset_known_ratio == 0.7
    assert cfg.far_targets == [0.01, 0.001]
    assert cfg.name == "" and cfg.log_interval == 50
    assert cfg.run_root == "results/train"


def test_registration_quality_settings_reach_config():
    """default.yaml 의 reg_* 값이 Config 필드로 실제 전달되어야 한다.

    Config.load 는 hasattr 로 미지의 키를 버리므로, 필드가 없으면 YAML 값이
    조용히 무시되고 호출부(extractor/model.py)의 getattr 기본값만 쓰인다.
    """
    default_yaml = Path(__file__).parent.parent / "reid" / "cfg" / "default.yaml"
    cfg = Config.load(str(default_yaml))
    assert cfg.reg_blur_threshold == 30.0
    assert cfg.reg_min_crop_size == 64
    assert cfg.reg_min_det_conf == 0.60

    overridden = Config.load(str(default_yaml), args=["reg_min_crop_size=128"])
    assert overridden.reg_min_crop_size == 128
