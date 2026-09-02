import os
from pathlib import Path
from typing import Optional

import timm
import torch

from lumipet.models.extractor.model import ExtractorModel
from lumipet.utils.logger import LOGGER


class MegaDesExtractorModel(ExtractorModel):
    """
    Feature Extractor Model wrapper for MegaDescriptor and native timm backbones.
    """
    def __init__(
            self,
            model_path: Optional[str] = None,
            model_name: Optional[str] = None,
            cfg=None
        ) -> None:
        from lumipet.core.config import get_config
        cfg_inst = cfg or get_config()
        m_path = model_path or cfg_inst.extractor_weights
        m_name = model_name or cfg_inst.model_name

        self.embedding_size = 0
        super().__init__(model_path=m_path, model_name=m_name, cfg=cfg_inst)

    def _load_model(self, weights: str) -> None:
        """Load raw timm backbone and infer feature dimension dynamically."""
        self.model = timm.create_model(self.model_name, pretrained=True, num_classes=0)

        # Adjust imgsz dynamically based on model's default expected input size
        if hasattr(self.model, 'default_cfg') and 'input_size' in self.model.default_cfg:
            model_imgsz = self.model.default_cfg['input_size'][1]
            if self.cfg.imgsz != model_imgsz:
                LOGGER.info(f"Adjusting configuration imgsz from {self.cfg.imgsz} to {model_imgsz} to match model requirements.")
                self.cfg.imgsz = model_imgsz

        # Infer embedding size dynamically using dummy input
        self.model.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, self.cfg.imgsz, self.cfg.imgsz)
            self.embedding_size = self.model(dummy).shape[1]

        if weights and os.path.exists(weights):
            try:
                from lumipet.utils.checkpoint import load_checkpoint
                ckpt = load_checkpoint(weights, map_location=self.cfg.device)
                self.model.load_state_dict(ckpt["model"])
                LOGGER.info(
                    f"🚀 Extractor loaded: '{Path(weights).name}' "
                    f"(Device: {self.cfg.device}, Dim: {self.embedding_size}, "
                    f"Format: {ckpt.get('format', 'wrapper')})"
                )
            except Exception as e:
                # torch의 size mismatch 메시지는 수십 줄이라 요약만 노출하고
                # 전문은 DEBUG로 내린다. 백본을 바꾸면 흔히 마주치는 경로다.
                first_line = str(e).strip().splitlines()[0]
                LOGGER.error(
                    f"Failed loading weights from '{Path(weights).name}': {first_line} "
                    f"(전체 메시지는 verbose=DEBUG). Pretrained 백본으로 계속합니다."
                )
                LOGGER.debug(f"Full weight-loading error: {e}")

        # Gradient checkpointing: 속도를 약 30% 내주고 활성화 메모리를 크게 아낀다.
        if getattr(self.cfg, "grad_checkpointing", False):
            if hasattr(self.model, "set_grad_checkpointing"):
                self.model.set_grad_checkpointing(enable=True)
                LOGGER.debug("Gradient checkpointing enabled on backbone.")
            else:
                LOGGER.warning(
                    f"'{self.model_name}' does not support set_grad_checkpointing. Skipped."
                )

    def _get_trainer(self) -> "MegaDesExtractorTrainer":
        """Return the training wrapper."""
        from lumipet.models.extractor.mega_descriptor.train import MegaDesExtractorTrainer
        return MegaDesExtractorTrainer(self.cfg, model_instance=self)

    def _get_validator(self) -> "ExtractorValidator":
        """Return the validation wrapper."""
        from lumipet.models.extractor.val import ExtractorValidator
        return ExtractorValidator(self.cfg)
