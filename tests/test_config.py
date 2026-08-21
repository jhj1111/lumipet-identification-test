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
