import os
from typing import Any, Optional

import timm
import torch
import torch.nn as nn

from reid.models.extractor.embedding import EmbeddingStore
from reid.models.extractor.model import ExtractorModel
from reid.models.extractor.predict import ExtractorPredictor


class MegaDesExtractorModel(ExtractorModel):
    """
    Feature Extractor Model wrapper using MegaDescriptor.
    Supports dynamic projection loading (PEFT) and full backbone+projection fine-tuned weights (Step 2).
    """
    def __init__(self, model_path: Optional[str] = None, model_name: str = None, cfg=None) -> None:
        from reid.core.config import get_config
        cfg_inst = cfg or get_config()
        m_path = model_path or cfg_inst.extractor_weights
        m_name = model_name or cfg_inst.model_name
        
        super().__init__(model_path=m_path, model_name=m_name)
        self.embedding_size = 1536  # Default for raw Swin-L backbone
        self._load_model(self.model_path)

    def _load_combined_weights(self, combined_model: nn.Module, weights_path: str) -> bool:
        """
        Loads backbone and projection weights into CombinedModel from step1/step2 checkpoints or raw state_dict.
        Returns True if successful, False otherwise.
        """
        from reid.utils import LOGGER
        from pathlib import Path

        if not weights_path or not os.path.exists(weights_path):
            LOGGER.warning("No custom weights provided or file path does not exist.")
            return False

        try:
            checkpoint = torch.load(weights_path, map_location=self.cfg.device, weights_only=False)
            
            # Case 1: Checkpoint dictionary with 'model' key (step1/step2 checkpoint)
            if isinstance(checkpoint, dict) and 'model' in checkpoint:
                combined_model.load_state_dict(checkpoint['model'], strict=False)
                LOGGER.info(f"🚀 Extractor loaded: '{Path(weights_path).name}' (Device: {self.cfg.device}, Dim: 512, Format: PyTorch)")
                return True
                
            # Case 2: Checkpoint dictionary containing only 'projection'
            elif isinstance(checkpoint, dict) and 'projection' in checkpoint:
                combined_model.projection.load_state_dict(checkpoint['projection'])
                LOGGER.info(f"🚀 Extractor projection loaded: '{Path(weights_path).name}' (Device: {self.cfg.device}, Dim: 512, Format: PyTorch)")
                return True
                
            # Case 3: Raw state dict
            elif isinstance(checkpoint, dict):
                first_key = next(iter(checkpoint.keys()))
                if first_key.startswith('backbone.') or first_key.startswith('projection.'):
                    combined_model.load_state_dict(checkpoint, strict=False)
                else:
                    combined_model.projection.load_state_dict(checkpoint)
                LOGGER.info(f"🚀 Extractor loaded raw state_dict: '{Path(weights_path).name}' (Device: {self.cfg.device}, Dim: 512, Format: PyTorch)")
                return True
                
        except Exception as e:
            LOGGER.error(f"Error loading weights from '{weights_path}': {e}")
            
        return False

    def _load_model(self, weights: str):
        """Build model architecture and attempt combined weights loading."""
        from reid.utils import LOGGER
        backbone = timm.create_model(self.model_name, pretrained=True, num_classes=0)
        for param in backbone.parameters():
            param.requires_grad = False
        
        num_features = getattr(backbone, 'num_features', 1536)
        projection = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.PReLU(),
        )

        class CombinedModel(nn.Module):
            def __init__(self, backbone, projection):
                super().__init__()
                self.backbone = backbone
                self.projection = projection
                self.has_custom_weights = False
            
            def forward(self, x):
                with torch.no_grad():
                    features = self.backbone(x)
                if self.has_custom_weights:
                    return self.projection(features)
                return features

        combined_model = CombinedModel(backbone, projection)
        
        # Load weights and adjust dimensions dynamically
        if self._load_combined_weights(combined_model, weights):
            combined_model.has_custom_weights = True
            self.embedding_size = 512
        else:
            LOGGER.info(f"Falling back to raw backbone model '{self.model_name}' ({num_features}-dim).")
            combined_model.has_custom_weights = False
            self.embedding_size = num_features

        self.model = combined_model


    def _get_trainer(self) -> "ExtractorTrainer":
        from reid.models.extractor.mega_descriptor.train import MegaDesExtractorTrainer
        return MegaDesExtractorTrainer(self.cfg, model_instance=self)

    def _get_validator(self) -> "ExtractorValidator":
        from reid.models.extractor.val import ExtractorValidator
        return ExtractorValidator(self.cfg)