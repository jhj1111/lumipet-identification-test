from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from wildlife_tools.train.objective import ArcFaceLoss

from reid.benchmark import BenchmarkSet, evaluate as benchmark_evaluate
from reid.core import metrics
from reid.data.loader import CatDataLoader
from reid.engine.trainer import BaseTrainer
from reid.utils.logger import LOGGER


class MegaDesExtractorTrainer(BaseTrainer):
    """
    Trainer implementation for MegaDesExtractorModel fine-tuning using ArcFace loss.

    검증은 ArcFace W 기반 분류 정확도가 아니라 retrieval 지표를 쓴다. W는 학습
    클래스의 중심 벡터일 뿐이고, 배포 환경에서는 갤러리 임베딩과 검색으로 비교하기
    때문이다.
    """

    def __init__(self, cfg: Optional[Any] = None, model_instance: Optional[Any] = None) -> None:
        super().__init__(cfg)
        self.model_instance = model_instance
        self.data: Optional[CatDataLoader] = None
        self.recommended_thresholds: Dict[float, Tuple[float, float]] = {}
        self.bench: Optional[BenchmarkSet] = None

    # ------------------------------------------------------------------
    # Template hooks
    # ------------------------------------------------------------------

    def get_model(self) -> nn.Module:
        return self.model_instance.model

    def get_dataloader(self) -> tuple:
        cfg = self.cfg
        self.data = CatDataLoader(
            cfg.dataset_path,
            imgsz=cfg.imgsz,
            min_images_per_id=getattr(cfg, "min_images_per_id", 4),
            augment=getattr(cfg, "augment", "medium"),
        )
        self.data.split(
            openset_ratio=getattr(cfg, "openset_ratio", 0.1),
            known_ratio=getattr(cfg, "openset_known_ratio", 0.7),
            test_size=cfg.test_size,
        )
        return self.data.get_loaders(
            batch_size=cfg.batch_size,
            pk_k=getattr(cfg, "pk_k", 4),
            num_workers=getattr(cfg, "num_workers", 0),
        )

    def build_criterion(self) -> nn.Module:
        num_classes = len(self.data.label_to_idx)
        return ArcFaceLoss(
            num_classes=num_classes,
            embedding_size=self.model_instance.embedding_size,
            margin=getattr(self.cfg, "arcface_margin", 0.35),
            scale=getattr(self.cfg, "arcface_scale", 64.0),
        ).to(self.device)

    def _make_optimizer(self) -> torch.optim.Optimizer:
        """백본과 ArcFace의 학습 가능한 W를 함께 최적화한다."""
        return optim.AdamW(
            list(self.model.parameters()) + list(self.criterion.parameters()),
            lr=self.cfg.lr,
            weight_decay=getattr(self.cfg, "weight_decay", 0.05),
        )

    def setup(self) -> None:
        super().setup()
        self.run_dir.save_json("holdout_labels.json", self.data.holdout_labels)
        self.bench = self._load_benchmark()
        self._check_monitor()

    def _load_benchmark(self) -> Optional[BenchmarkSet]:
        """배포 벤치마크를 읽는다. 경로가 비어 있으면 쓰지 않는다는 뜻이다."""
        path = getattr(self.cfg, "deploy_val_path", "")
        if not path:
            return None
        bench = BenchmarkSet.load(
            path, max_covered=getattr(self.cfg, "deploy_val_max_covered", None))
        LOGGER.info(f"배포 벤치마크 로드: {path} ({len(bench.items)} crops, "
                    f"unknown={'있음' if bench.has_unknown else '없음'})")
        return bench

    #: monitor 로 쓸 수 있는 배포 지표. BaseTrainer 가 metric > best 로 best 를 고르므로
    #: (engine/trainer.py) **클수록 좋은 지표만** 허용한다. deploy_eer 를 넣으면 EER 을
    #: 최대화해 가장 나쁜 체크포인트를 저장하게 된다.
    HIGHER_IS_BETTER_DEPLOY_METRICS = ("deploy_tar_far1", "deploy_auc", "deploy_genuine")

    def _check_monitor(self) -> None:
        """monitor 설정이 실제로 동작하는지 학습 시작 전에 확인한다.

        조용히 다른 지표로 폴백하거나 반대 방향으로 최적화하면, 학습이 끝난 뒤에야
        잘못된 체크포인트를 골랐다는 것을 알게 된다. 즉시 실패하는 편이 낫다.
        """
        monitor = getattr(self.cfg, "monitor", "openset_map")
        if not monitor.startswith("deploy_"):
            return
        if self.bench is None:
            raise ValueError(
                f"monitor='{monitor}' 인데 deploy_val_path 가 비어 있다. "
                f"검증 세트를 지정하거나 monitor 를 openset_map 으로 되돌릴 것."
            )
        if monitor not in self.HIGHER_IS_BETTER_DEPLOY_METRICS:
            raise ValueError(
                f"monitor='{monitor}' 는 쓸 수 없다. 학습 루프가 값이 클수록 좋다고 보고 "
                f"체크포인트를 고르므로 {list(self.HIGHER_IS_BETTER_DEPLOY_METRICS)} 중에서 "
                f"선택할 것. (deploy_eer 는 작을수록 좋은 지표라 반대로 동작한다)"
            )

    @torch.no_grad()
    def _embed_paths(self, paths: List[str]) -> np.ndarray:
        """이미지 경로 목록의 L2 정규화 임베딩. 순서를 보존한다."""
        if not paths:
            return np.empty((0, 0), dtype=np.float32)
        # make_eval_loader 는 shuffle=False, drop_last=False 라 순서가 보존된다.
        # 순서가 어긋나면 라벨과 임베딩이 엇갈려 지표가 조용히 틀어진다.
        items = [(p, "") for p in paths]
        loader = self.data.make_eval_loader(
            items, batch_size=self.cfg.batch_size,
            num_workers=getattr(self.cfg, "num_workers", 0),
        )
        return self._embed_loader(loader)

    def _benchmark_metrics(self) -> Dict[str, Any]:
        """배포 벤치마크 지표. 갤러리 임베딩은 모델이 바뀌므로 매번 다시 계산한다."""
        window = int(getattr(self.cfg, "deploy_val_window", 10))
        q = self.bench.accumulate(self._embed_paths(self.bench.paths), window)
        g = self._embed_paths(self.bench.gallery_paths)
        res = benchmark_evaluate(
            self.bench, q, g, self.bench.gallery_labels,
            far=float(getattr(self.cfg, "deploy_val_far", 0.01)),
            min_samples=int(getattr(self.cfg, "deploy_val_min_samples", 30)),
            bootstrap=int(getattr(self.cfg, "deploy_val_bootstrap", 0)),
        )
        self.run_dir.save_json("deploy_val.json", res)
        return {k: v for k, v in res.items() if k != "per_identity"}

    def compute_loss(self, model_outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.criterion(model_outputs, targets)

    def pre_epoch_hook(self) -> None:
        self.model.train()

    def save_model(self) -> None:
        """체크포인트는 BaseTrainer가 run 디렉터리에 저장한다."""

    def get_save_path(self) -> str:
        return str(self.run_dir.best_path)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _embed_loader(self, loader) -> np.ndarray:
        """loader 순서를 그대로 유지한 L2 정규화 임베딩."""
        self.model.eval()
        out = []
        for imgs, _ in loader:
            imgs = imgs.to(self.device, non_blocking=True)
            with self._autocast():
                feats = self.model(imgs)
            out.append(F.normalize(feats.float(), p=2, dim=1).cpu().numpy())
        return np.vstack(out) if out else np.empty((0, 0), dtype=np.float32)

    def _embed_items(self, items: List[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
        """(path, label) 목록의 임베딩과 문자열 라벨.

        gallery와 query는 라벨 집합이 다르므로 CatDataset의 정수 인덱스를 쓰면 안 된다.
        순서가 보존되는 순차 loader를 쓰고 라벨은 items에서 그대로 가져온다.
        """
        if not items:
            return np.empty((0, 0), dtype=np.float32), np.array([])
        loader = self.data.make_eval_loader(
            items, batch_size=self.cfg.batch_size,
            num_workers=getattr(self.cfg, "num_workers", 0),
        )
        return self._embed_loader(loader), np.array([lab for _, lab in items])

    def validate(self) -> Dict[str, Any]:
        cfg = self.cfg
        result: Dict[str, Any] = {}

        # 1. closed-set: 학습 개체의 val 이미지로 leave-one-out Rank-1
        if self.val_loader is not None and len(self.val_loader.dataset) > 1:
            val_emb = self._embed_loader(self.val_loader)
            val_labels = np.array([lab for _, lab in self.data.val_items])
            result["closed_rank1"] = metrics.leave_one_out_rank1(val_emb, val_labels)
        else:
            result["closed_rank1"] = 0.0

        # 2. open-set: 학습에서 제외한 개체로 실제 배포 조건을 잰다
        openset = self.data.get_openset_data()
        g_emb, g_labels = self._embed_items(openset["gallery"])
        q_emb, q_labels = self._embed_items(openset["query"])
        unknown = np.asarray(openset["unknown_mask"], dtype=bool)

        if len(g_labels) and len(q_labels):
            known = ~unknown
            if known.any():
                ranks = metrics.rank_k_accuracy(q_emb[known], q_labels[known],
                                                g_emb, g_labels, ks=(1, 5))
                result["openset_rank1"] = ranks.get(1, 0.0)
                result["openset_rank5"] = ranks.get(5, 0.0)
                result["openset_map"] = metrics.mean_average_precision(
                    q_emb[known], q_labels[known], g_emb, g_labels
                )
            else:
                result["openset_rank1"] = result["openset_rank5"] = result["openset_map"] = 0.0

            result.update({k: v for k, v in metrics.similarity_stats(q_emb, q_labels).items()
                           if k in ("intra_mean", "inter_mean", "separation")})

            genuine, impostor = metrics.genuine_impostor_scores(
                q_emb, q_labels, g_emb, g_labels, unknown
            )
            self.recommended_thresholds = {}
            for far in getattr(cfg, "far_targets", [0.01, 0.001]):
                thr, tar = metrics.threshold_at_far(genuine, impostor, far=float(far))
                self.recommended_thresholds[float(far)] = (thr, tar)
            first = float(getattr(cfg, "far_targets", [0.01])[0])
            result["thr_far1"], result["tar_at_far1"] = self.recommended_thresholds[first]

            self.run_dir.save_json("recommended_thresholds.json", {
                "far_targets": {str(far): {"threshold": thr, "tar": tar}
                                for far, (thr, tar) in self.recommended_thresholds.items()},
                "note": "config.yaml은 자동 변경하지 않습니다. 적용 여부는 직접 판단하세요.",
            })
        else:
            LOGGER.warning("Open-set holdout is empty; skipping open-set metrics.")
            for key in ("openset_rank1", "openset_rank5", "openset_map",
                        "intra_mean", "inter_mean", "separation",
                        "thr_far1", "tar_at_far1"):
                result[key] = 0.0

        # 배포 도메인 지표. monitor 가 이 키를 읽어 체크포인트를 고른다.
        if self.bench is not None:
            result.update(self._benchmark_metrics())

        return result
