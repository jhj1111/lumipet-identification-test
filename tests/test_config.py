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


def test_extractor_defaults_are_mega_descriptor():
    cfg = Config()
    assert cfg.extractor_type == "mega_descriptor"
    assert cfg.extractor_weights == "weights/mega_descriptor.pth"
    assert cfg.engine_extractor_path == "weights/mega_descriptor.engine"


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


def test_deploy_benchmark_defaults_are_off():
    """검증 세트 없이도 기존 학습이 그대로 돌아야 한다. 경로 기본값은 비어 있다."""
    cfg = Config()
    assert cfg.deploy_val_path == ""
    assert cfg.deploy_test_path == ""
    assert cfg.deploy_val_far == 0.01
    assert cfg.deploy_val_min_samples == 30
    assert cfg.deploy_val_window == 10


def test_monitor_default_is_unchanged():
    """기본값을 deploy 지표로 바꾸면 검증 세트 없는 환경이 즉시 깨진다."""
    assert Config().monitor == "openset_map"


def test_deploy_keys_present_in_default_yaml():
    default_yaml = Path(__file__).parent.parent / "reid" / "cfg" / "default.yaml"
    text = default_yaml.read_text()
    for key in ("deploy_val_path", "deploy_test_path", "deploy_val_far",
                "deploy_val_min_samples", "deploy_val_window"):
        assert f"{key}:" in text, f"default.yaml 에 {key} 가 없다"
