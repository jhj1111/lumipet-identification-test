import yaml
import sys
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, Optional, List, Union
from pathlib import Path

from reid.utils import get_cfg_path


@dataclass
class Config:
    # Model Paths
    detector_weights: str = "weights/yolo26n.pt"
    extractor_weights: str = "weights/mega_descriptor.pth"
    
    # Model Settings
    model_name: str = "hf-hub:BVRA/MegaDescriptor-L-384"
    extractor_type: str = "mega_descriptor"  # backbone label (metadata only, no dispatch)
    imgsz: int = 384
    conf: float = 0.25
    iou: float = 0.45
    
    # Re-ID Settings
    matcher_type: str = "faiss"  # "faiss" or "knn"
    matcher_index_type: str = "flat"  # "flat", "ivfflat", or "hnsw"
    faiss_nlist: int = 32
    faiss_nprobe: int = 4
    faiss_hnsw_m: int = 32
    faiss_min_ivf_vectors: int = 100
    threshold: float = 0.7
    k: int = 1
    identity_threshold_ratio: float = 0.8

    # 배포 도메인 벤치마크. 경로가 비어 있으면 배포 지표를 계산하지 않는다.
    # monitor 가 deploy_ 로 시작하는데 deploy_val_path 가 비어 있으면 학습이 즉시 실패한다.
    deploy_val_path: str = ""
    deploy_test_path: str = ""
    deploy_val_far: float = 0.01
    deploy_val_min_samples: int = 30
    deploy_val_window: int = 10
    deploy_val_max_covered: float = 0.25
    deploy_val_bootstrap: int = 200      # 트랙 단위 부트스트랩 반복 수. 0 이면 신뢰구간 생략
    use_weighted_mean: bool = True
    
    # Preprocessing Settings
    use_multi_scale_crop: bool = False
    multi_scale_factors: List[float] = field(default_factory=lambda: [0.85, 1.0, 1.15])
    use_alignment: bool = False
    alignment_method: str = "moments"
    
    # Model Acceleration Settings
    use_onnx: bool = False
    use_tensorrt: bool = False
    yolo_fp16: bool = False
    onnx_detector_path: str = "weights/yolo26n.onnx"
    onnx_extractor_path: str = "weights/mega_descriptor.onnx"
    engine_detector_path: str = "weights/yolo26n.engine"
    engine_extractor_path: str = "weights/mega_descriptor.engine"
    
    # Tracking & Hysteresis Settings
    threshold_candidate: float = 0.70
    threshold_lock: float = 0.85
    threshold_hysteresis: float = 0.55
    candidate_interval: int = 20
    lock_interval: int = 60
    unknown_interval: int = 10
    
    # Image Quality Filters
    min_bbox_width: int = 32
    min_bbox_height: int = 32
    blur_threshold: float = 10.0

    # Train, Val Settings
    batch_size: int = 32
    test_size: float = 0.2
    epochs: int = 5
    lr: float = 0.00005
    optimizer: str = "AdamW"
    weight_decay: float = 0.05
    arcface_margin: float = 0.35
    arcface_scale: float = 64.0
    accumulation_steps: int = 1
    grad_checkpointing: bool = True
    amp: bool = True
    amp_dtype: str = "bf16"              # "bf16" or "fp16"
    scheduler: str = "onecycle"          # "onecycle", "cosine", or "none"
    warmup_pct: float = 0.1
    patience: int = 5
    monitor: str = "openset_map"
    num_workers: int = 4
    resume: str = ""
    reset_head: bool = False
    min_images_per_id: int = 4
    pk_k: int = 4
    augment: str = "medium"              # "none", "light", "medium", or "strong"
    openset_ratio: float = 0.1
    openset_known_ratio: float = 0.7
    far_targets: List[float] = field(default_factory=lambda: [0.01, 0.001])
    name: str = ""
    log_interval: int = 50
    run_root: str = "results/train"

    # DB Paths
    db_path: str = "embeddings/db.npz"
    dataset_path: Union[str, List[str]] = "datasets/"
    
    # Run Settings
    device: str = "cuda" # or "cpu"
    save: bool = False
    save_path: Optional[str] = None
    show: bool = True
    dev: bool = False
    tracker: str = "cfg/trackers/fasttrack.yaml"
    fp16: bool = True
    verbose: Union[bool, str] = "INFO"
    log_file: Optional[str] = None


    
    # CLI Task Controls
    mode: str = "predict"
    source: Union[str, int] = "0"
    label: str = "Unknown"
    skip_detector: bool = False

    def __repr__(self) -> str:
        lines = [f"{self.__class__.__name__}("]

        for key, value in vars(self).items():
            lines.append(f"    {key}={value!r},")

        lines.append(")")
        return "\n".join(lines)

    def __post_init__(self) -> None:
        pass

    @classmethod
    def load(cls, yaml_path: Union[str, Path], args: Optional[List[str]] = None) -> "Config":
        """Load config from YAML and override with CLI arguments."""
        config = cls()
        
        # 1. Load from YAML if exists
        if yaml_path and Path(yaml_path).exists():
            with open(yaml_path, "r") as f:
                yaml_data = yaml.safe_load(f)
                if yaml_data:
                    for k, v in yaml_data.items():
                        if hasattr(config, k):
                            setattr(config, k, v)
        
        # 2. Override with CLI arguments (key=value style)
        target_args = sys.argv[1:] if args is None else args
        cli_args = cls._parse_cli(target_args)
        for k, v in cli_args.items():
            if hasattr(config, k):
                # Type conversion based on default value type
                default_val = getattr(config, k)
                try:
                    if isinstance(default_val, bool):
                        setattr(config, k, str(v).lower() in ("true", "1", "yes"))
                    elif isinstance(default_val, list):
                        parts = [s.strip() for s in str(v).split(",") if s.strip()]
                        elem_type = type(default_val[0]) if default_val else str
                        try:
                            setattr(config, k, [elem_type(s) for s in parts])
                        except (ValueError, TypeError):
                            setattr(config, k, parts)
                    elif default_val is None:
                        setattr(config, k, v)
                    else:
                        setattr(config, k, type(default_val)(v))
                except (ValueError, TypeError):
                    setattr(config, k, v)
            else:
                # Allow dynamic insertion of unknown keys as strings
                setattr(config, k, v)
        
        # 3. dataset_path: comma-separated value means multiple dataset roots
        if isinstance(config.dataset_path, str) and "," in config.dataset_path:
            config.dataset_path = [p.strip() for p in config.dataset_path.split(",") if p.strip()]

        # 4. Auto-select device (Handle CUDA fallback)
        from reid.utils.checks import select_device
        from reid.utils.logger import set_logging
        config.device = select_device(config.device)
        set_logging(verbose=config.verbose, log_file=config.log_file)
                    
        return config


    @staticmethod
    def _parse_cli(args: List[str]) -> Dict[str, Any]:
        """Parse 'key=value' strings from CLI arguments."""
        result = {}
        for arg in args:
            if "=" in arg:
                k, v = arg.split("=", 1)
                result[k] = v
        return result

    def save_config(self, path: str) -> None:
        """Save current config to YAML."""
        with open(path, "w") as f:
            yaml.dump(asdict(self), f)

    @property
    def onnx_detector(self) -> str:
        from reid.utils import get_accelerated_model_path
        return get_accelerated_model_path(
            self.detector_weights,
            ".onnx",
            getattr(self, "onnx_detector_path", None)
        )

    @property
    def engine_detector(self) -> str:
        from reid.utils import get_accelerated_model_path
        return get_accelerated_model_path(
            self.detector_weights,
            ".engine",
            getattr(self, "engine_detector_path", None)
        )

    @property
    def onnx_extractor(self) -> str:
        from reid.utils import get_accelerated_model_path
        return get_accelerated_model_path(
            self.extractor_weights,
            ".onnx",
            getattr(self, "onnx_extractor_path", None)
        )

    @property
    def engine_extractor(self) -> str:
        from reid.utils import get_accelerated_model_path
        return get_accelerated_model_path(
            self.extractor_weights,
            ".engine",
            getattr(self, "engine_extractor_path", None)
        )


_config = None

def get_config(yaml_path: Union[str, Path, None] = None, args: Optional[List[str]] = None, reload: bool = False) -> Config:
    global _config
    yaml_path = get_cfg_path(yaml_path)
    if _config is None or reload or args is not None:
        _config = Config.load(yaml_path=yaml_path, args=args)
    return _config
