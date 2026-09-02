import math
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from tqdm import tqdm

from lumipet.core.config import get_config
from lumipet.utils.checkpoint import load_checkpoint, save_checkpoint, set_random_states
from lumipet.utils.logger import LOGGER, set_logging
from lumipet.utils.run import RunDirectory, format_banner, format_epoch_line, format_summary

MAX_CONSECUTIVE_NAN = 20


class BaseTrainer(ABC):
    """
    Abstract Base Class for model training using Template Method.
    Encapsulates the training loop, AMP, gradient accumulation, LR scheduling,
    early stopping, checkpointing and logging.
    """

    def __init__(self, cfg=None) -> None:
        self.cfg = cfg or get_config()
        self.device = self.cfg.device
        self.model = None
        self.optimizer = None
        self.criterion = None
        self.objective = None
        self.scheduler = None
        self.scaler = None
        self.train_loader = None
        self.val_loader = None

        self.run_dir: Optional[RunDirectory] = None
        self.start_epoch = 0
        self.best_metric = -float("inf")
        self.best_epoch = -1
        self.total_steps = 0
        self.scheduler_per_step = False
        self.last_metrics: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Template hooks
    # ------------------------------------------------------------------

    @abstractmethod
    def get_model(self) -> nn.Module:
        """Return the neural network model to be trained."""

    @abstractmethod
    def get_dataloader(self) -> tuple:
        """Return (train_loader, val_loader) loaders."""

    @abstractmethod
    def compute_loss(self, model_outputs, targets) -> torch.Tensor:
        """Compute model loss output."""

    @abstractmethod
    def validate(self) -> Union[float, Dict[str, Any]]:
        """Return the monitored metric, or a dict of metrics."""

    @abstractmethod
    def save_model(self) -> None:
        """Deprecated hook kept for compatibility; checkpointing is handled here."""

    @abstractmethod
    def get_save_path(self) -> str:
        """Return weight file save path."""

    def build_criterion(self) -> nn.Module:
        """Override to provide the training objective."""
        return nn.CrossEntropyLoss()

    def _make_optimizer(self) -> torch.optim.Optimizer:
        """Override to control which parameters are optimized."""
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.lr,
            weight_decay=getattr(self.cfg, "weight_decay", 0.0),
        )

    def pre_epoch_hook(self) -> None:
        """Optional hook executed at the beginning of each epoch."""

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        cfg = self.cfg

        self.model = self.get_model()
        self.model.to(self.device)
        self.train_loader, self.val_loader = self.get_dataloader()
        if self.train_loader is None or len(self.train_loader) == 0:
            raise ValueError("Training dataset is empty. Check dataset_path.")

        self.criterion = self.build_criterion()
        self.objective = self.criterion
        self.optimizer = self._make_optimizer()

        self.run_dir = RunDirectory(root=getattr(cfg, "run_root", "results/train"),
                                    name=getattr(cfg, "name", ""))
        set_logging(verbose=getattr(cfg, "verbose", "INFO"), log_file=str(self.run_dir.log_path))
        self.run_dir.save_config(cfg)

        accum = max(1, int(getattr(cfg, "accumulation_steps", 1)))
        steps_per_epoch = math.ceil(len(self.train_loader) / accum)
        self.scheduler = self.build_scheduler(self.optimizer, steps_per_epoch)

        use_fp16_scaler = (
            getattr(cfg, "amp", False)
            and getattr(cfg, "amp_dtype", "bf16") == "fp16"
            and "cuda" in str(self.device)
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

        self.start_epoch, self.best_metric = self._maybe_resume()
        LOGGER.info(format_banner(self._banner_info(steps_per_epoch)))

    def build_scheduler(self, optimizer, steps_per_epoch: int):
        """OneCycle은 스텝 단위, Cosine은 에폭 단위로 진행한다."""
        kind = str(getattr(self.cfg, "scheduler", "none")).lower()
        epochs = int(self.cfg.epochs)

        if kind == "onecycle":
            # 잔여 배치 flush 를 포함한 실제 스텝 수와 정확히 일치해야 한다.
            self.total_steps = steps_per_epoch * epochs
            self.scheduler_per_step = True
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=self.cfg.lr, total_steps=self.total_steps,
                pct_start=float(getattr(self.cfg, "warmup_pct", 0.1)),
            )
        if kind == "cosine":
            self.total_steps = 0
            self.scheduler_per_step = False
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs, eta_min=self.cfg.lr * 1e-3
            )

        self.total_steps = 0
        self.scheduler_per_step = False
        return None

    def _banner_info(self, steps_per_epoch: int) -> Dict[str, Any]:
        cfg = self.cfg
        n_params = sum(p.numel() for p in self.model.parameters())
        n_train_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        stats = getattr(getattr(self, "data", None), "stats", {}) or {}
        pk_k = int(getattr(cfg, "pk_k", 0) or 0)
        batch = int(getattr(cfg, "batch_size", 0) or 0)

        return {
            "run_path": str(self.run_dir.path),
            "model_name": getattr(cfg, "model_name", "-"),
            "imgsz": getattr(cfg, "imgsz", "-"),
            "embed_dim": getattr(getattr(self, "model_instance", None), "embedding_size", "-"),
            "n_params_m": n_params / 1e6,
            "n_trainable_m": n_train_params / 1e6,
            "n_roots": stats.get("n_roots", "-"),
            "n_ids": stats.get("n_ids", len(self._current_label_to_idx()) or "-"),
            "n_imgs": stats.get("n_imgs", "-"),
            "n_train": stats.get("n_train", "-"),
            "n_val": stats.get("n_val", "-"),
            "n_holdout": stats.get("n_holdout", "-"),
            "n_known": stats.get("n_known", "-"),
            "n_unknown": stats.get("n_unknown", "-"),
            "batch_size": batch,
            "pk_p": max(1, batch // pk_k) if pk_k else "-",
            "pk_k": pk_k or "-",
            "accumulation_steps": max(1, int(getattr(cfg, "accumulation_steps", 1))),
            "num_workers": getattr(cfg, "num_workers", "-"),
            "optimizer": getattr(cfg, "optimizer", "AdamW"),
            "lr": getattr(cfg, "lr", "-"),
            "weight_decay": getattr(cfg, "weight_decay", "-"),
            "scheduler": getattr(cfg, "scheduler", "none"),
            "warmup_pct": float(getattr(cfg, "warmup_pct", 0.0)),
            "margin": getattr(cfg, "arcface_margin", "-"),
            "scale": getattr(cfg, "arcface_scale", "-"),
            "device": self.device,
            "amp_dtype": getattr(cfg, "amp_dtype", "off") if getattr(cfg, "amp", False) else "off",
            "grad_checkpointing": getattr(cfg, "grad_checkpointing", False),
            "resume": getattr(cfg, "resume", ""),
            "monitor": getattr(cfg, "monitor", "-"),
            "patience": getattr(cfg, "patience", "-"),
            "steps_per_epoch": steps_per_epoch,
        }

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------

    def _current_label_to_idx(self) -> Dict[str, int]:
        dataset = getattr(self.train_loader, "dataset", None)
        return dict(getattr(dataset, "label_to_idx", {}) or {})

    def _current_embedding_size(self) -> Optional[int]:
        return getattr(getattr(self, "model_instance", None), "embedding_size", None)

    def _meta(self) -> Dict[str, Any]:
        return {
            "label_to_idx": self._current_label_to_idx(),
            "num_classes": len(self._current_label_to_idx()),
            "embedding_size": self._current_embedding_size(),
            "model_name": getattr(self.cfg, "model_name", None),
            "imgsz": getattr(self.cfg, "imgsz", None),
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "total_steps": self.total_steps,
        }

    def _maybe_resume(self) -> Tuple[int, float]:
        path = getattr(self.cfg, "resume", "") or ""
        if not path:
            return 0, -float("inf")

        ckpt = load_checkpoint(path, map_location=self.device)
        meta = ckpt.get("meta", {}) or {}

        # 정체성 필드 불일치는 다른 백본의 체크포인트를 잘못 이어받는 사고다.
        identity = {
            "model_name": getattr(self.cfg, "model_name", None),
            "imgsz": getattr(self.cfg, "imgsz", None),
            "embedding_size": self._current_embedding_size(),
        }
        for field, current in identity.items():
            saved = meta.get(field)
            if saved is not None and current is not None and saved != current:
                raise ValueError(
                    f"체크포인트의 {field}({saved})가 현재 설정({current})과 다릅니다. "
                    f"다른 백본의 체크포인트를 이어받으려 하고 있습니다."
                )

        self.model.load_state_dict(ckpt["model"])

        # raw state_dict 는 학습 상태를 담고 있지 않다. epoch을 1로 밀면 아무 이유 없이
        # 첫 epoch을 건너뛰게 되므로 백본 초기값으로만 취급한다.
        if ckpt.get("format") == "raw":
            LOGGER.info(
                f"'{path}' 는 raw state_dict 입니다. 백본만 이어받고 epoch 0부터 시작합니다."
            )
            return 0, -float("inf")

        if getattr(self.cfg, "reset_head", False):
            LOGGER.info("reset_head=True: 백본만 이어받고 objective/optimizer/scheduler는 새로 시작합니다.")
            return 0, -float("inf")

        saved_map = meta.get("label_to_idx") or {}
        current_map = self._current_label_to_idx()
        if saved_map and current_map and saved_map != current_map:
            if len(saved_map) != len(current_map):
                raise ValueError(
                    f"체크포인트는 {len(saved_map)}개 클래스로 학습되었으나 현재 데이터셋은 "
                    f"{len(current_map)}개입니다. 백본만 이어받으려면 reset_head=True 를 지정하세요."
                )
            only_ckpt = sorted(set(saved_map) - set(current_map))[:5]
            only_now = sorted(set(current_map) - set(saved_map))[:5]
            raise ValueError(
                "라벨 매핑이 일치하지 않습니다 (클래스 수는 같지만 구성이 다름). "
                f"체크포인트에만 있는 라벨: {only_ckpt} / 현재에만 있는 라벨: {only_now}. "
                "백본만 이어받으려면 reset_head=True 를 지정하세요."
            )

        if "objective" in ckpt and self.objective is not None:
            self.objective.load_state_dict(ckpt["objective"])
        if "optimizer" in ckpt and self.optimizer is not None:
            self.optimizer.load_state_dict(ckpt["optimizer"])

        # setup()이 현재 total_steps로 스케줄러를 이미 새로 만들어 둔 상태다.
        # 저장값과 다르면 저장된 상태를 불러오지 않는 것이 곧 "재생성"이다.
        saved_steps = meta.get("total_steps", 0)
        if self.scheduler is not None and self.scheduler_per_step and saved_steps != self.total_steps:
            LOGGER.warning(
                f"스케줄러 total_steps가 다릅니다 (저장 {saved_steps} / 현재 {self.total_steps}). "
                f"저장된 스케줄러 상태를 버리고 현재 설정으로 새로 시작합니다."
            )
        elif "scheduler" in ckpt and self.scheduler is not None:
            self.scheduler.load_state_dict(ckpt["scheduler"])

        set_random_states(ckpt.get("rng_states"))

        start = int(ckpt.get("epoch", 0)) + 1
        best = float(meta.get("best_metric", -float("inf")))
        self.best_epoch = int(meta.get("best_epoch", -1))
        LOGGER.info(f"체크포인트를 이어받았습니다: '{path}' (epoch {start}부터 시작)")
        return start, best

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _autocast(self):
        """AMP는 CUDA에서만 켠다.

        CPU autocast는 지원되기는 하지만 ArcFace 같은 fp32 파라미터와 dtype이
        충돌한다. AMP의 목적이 GPU 메모리/속도이므로 CPU에서는 끄는 것이 맞다.
        """
        on_cuda = "cuda" in str(self.device)
        device_type = "cuda" if on_cuda else "cpu"
        dtype = torch.bfloat16 if getattr(self.cfg, "amp_dtype", "bf16") == "bf16" else torch.float16
        return torch.amp.autocast(device_type=device_type, dtype=dtype,
                                  enabled=bool(getattr(self.cfg, "amp", False)) and on_cuda)

    def _optimizer_step(self) -> None:
        if self.scaler is not None and self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.scheduler is not None and self.scheduler_per_step:
            self.scheduler.step()

    def train_epoch(self, epoch: int) -> float:
        cfg = self.cfg
        accum = max(1, int(getattr(cfg, "accumulation_steps", 1)))
        log_interval = int(getattr(cfg, "log_interval", 50))

        self.model.train()
        self.pre_epoch_hook()
        self.optimizer.zero_grad(set_to_none=True)

        losses = []
        consecutive_nan = 0
        last_i = -1
        data_start = time.perf_counter()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}", leave=False)
        for i, (imgs, labels) in enumerate(pbar):
            last_i = i
            data_ms = (time.perf_counter() - data_start) * 1000.0
            compute_start = time.perf_counter()

            imgs = imgs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with self._autocast():
                outputs = self.model(imgs)
                loss = self.compute_loss(outputs, labels)

            if not torch.isfinite(loss):
                consecutive_nan += 1
                LOGGER.warning(
                    f"Non-finite loss at epoch {epoch + 1} batch {i} "
                    f"(consecutive {consecutive_nan}/{MAX_CONSECUTIVE_NAN}). Skipping step."
                )
                if consecutive_nan >= MAX_CONSECUTIVE_NAN:
                    raise RuntimeError(
                        f"Loss was non-finite for {MAX_CONSECUTIVE_NAN} consecutive batches."
                    )
                data_start = time.perf_counter()
                continue
            consecutive_nan = 0

            scaled = loss / accum
            if self.scaler is not None and self.scaler.is_enabled():
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()

            if (i + 1) % accum == 0:
                self._optimizer_step()

            losses.append(float(loss.detach().cpu()))
            compute_ms = (time.perf_counter() - compute_start) * 1000.0
            lr = self.optimizer.param_groups[0]["lr"]
            pbar.set_postfix({"loss": f"{losses[-1]:.4f}", "lr": f"{lr:.1e}"})

            if log_interval and i % log_interval == 0:
                LOGGER.debug(
                    f"b {i}/{len(self.train_loader)}  loss {losses[-1]:.4f}  lr {lr:.1e}  "
                    f"data {data_ms:.0f}ms / compute {compute_ms:.0f}ms  "
                    f"VRAM {self._vram_gb():.1f}GB  accum {(i % accum) + 1}/{accum}"
                )
            data_start = time.perf_counter()

        # 잔여 배치 flush — 버리면 스케줄러 step 수가 total_steps와 어긋난다.
        if last_i >= 0 and (last_i + 1) % accum != 0:
            self._optimizer_step()

        return float(sum(losses) / len(losses)) if losses else 0.0

    def _vram_gb(self) -> float:
        if torch.cuda.is_available() and "cuda" in str(self.device):
            return torch.cuda.max_memory_allocated() / 1024 ** 3
        return 0.0

    def train(self) -> Dict[str, Any]:
        self.setup()
        cfg = self.cfg
        monitor = getattr(cfg, "monitor", "openset_map")
        patience_limit = int(getattr(cfg, "patience", 5))
        patience = 0
        early_stopped = False
        started = time.perf_counter()
        epochs_done = 0

        for epoch in range(self.start_epoch, int(cfg.epochs)):
            epoch_start = time.perf_counter()
            loss = self.train_epoch(epoch)

            if self.scheduler is not None and not self.scheduler_per_step:
                self.scheduler.step()

            result = self.validate()
            metrics = dict(result) if isinstance(result, dict) else {monitor: float(result)}
            self.last_metrics = metrics
            metric = float(metrics.get(monitor, -float("inf")))

            epoch_sec = time.perf_counter() - epoch_start
            n_seen = len(self.train_loader) * getattr(self.train_loader, "batch_size", 1)
            epochs_done = epoch + 1

            is_best = metric > self.best_metric
            if is_best:
                self.best_metric, self.best_epoch = metric, epoch + 1
                patience = 0
            else:
                patience += 1

            save_checkpoint(
                self.run_dir.last_path, model=self.model, objective=self.objective,
                optimizer=self.optimizer, scheduler=self.scheduler, epoch=epoch,
                cfg=cfg, meta=self._meta(),
            )
            if is_best:
                save_checkpoint(
                    self.run_dir.best_path, model=self.model, objective=self.objective,
                    optimizer=self.optimizer, scheduler=self.scheduler, epoch=epoch,
                    cfg=cfg, meta=self._meta(),
                )

            row = {
                "epoch": epoch + 1,
                "train_loss": round(loss, 5),
                "lr": self.optimizer.param_groups[0]["lr"],
                **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in metrics.items()},
                "epoch_sec": round(epoch_sec, 1),
                "vram_peak": round(self._vram_gb(), 2),
            }
            self.run_dir.log_epoch(row)

            remaining = int(cfg.epochs) - (epoch + 1)
            LOGGER.info(format_epoch_line({
                "epoch": epoch + 1, "epochs": int(cfg.epochs), "loss": loss,
                "lr": self.optimizer.param_groups[0]["lr"],
                "elapsed": f"{epoch_sec:.0f}s",
                "img_s": n_seen / max(epoch_sec, 1e-6),
                "vram_gb": self._vram_gb(),
                "eta": f"{epoch_sec * remaining:.0f}s",
                "is_best": is_best, **metrics,
            }))

            if patience >= patience_limit:
                LOGGER.warning(
                    f"Early stopping at epoch {epoch + 1} (no improvement in "
                    f"{patience_limit} epochs)."
                )
                early_stopped = True
                break

        LOGGER.info(format_summary({
            "duration": f"{time.perf_counter() - started:.0f}s",
            "epochs_done": epochs_done, "epochs": int(cfg.epochs),
            "early_stopped": early_stopped,
            "best_epoch": self.best_epoch, "best_metric": self.best_metric,
            "monitor": monitor, "weights": str(self.run_dir.best_path),
            "thresholds": getattr(self, "recommended_thresholds", None),
            **{k: v for k, v in self.last_metrics.items()
               if k in ("intra_mean", "inter_mean", "separation")},
        }))
        return self.last_metrics
