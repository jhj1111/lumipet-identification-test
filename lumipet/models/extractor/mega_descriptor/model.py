import os
from pathlib import Path
from typing import Optional

import numpy as np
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
        self.backend = "torch"
        self.session = None
        super().__init__(model_path=m_path, model_name=m_name, cfg=cfg_inst)

    def _load_model(self, weights: str) -> None:
        """가중치 확장자가 백엔드를 정한다."""
        if str(weights).lower().endswith(".onnx"):
            self.backend = "onnx"
            self._load_onnx(weights)
        else:
            self.backend = "torch"
            self._load_torch(weights)

    def _load_onnx(self, weights: str) -> None:
        """ONNX 세션만 만든다. timm 백본은 만들지 않는다 (추론 전용 백엔드).

        큰 모델은 가중치가 '<name>.onnx.data' 사이드카로 분리된다. ORT 가 인접
        파일에서 자동으로 찾으므로 경로는 .onnx 만 주면 되지만, 사이드카가 없으면
        세션 생성이 실패한다.
        """
        self.model = None
        if not weights or not os.path.exists(weights):
            raise RuntimeError(
                f"ONNX backend requires an existing file, but '{weights}' was not found."
            )

        try:
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError(
                "ONNX backend requires onnxruntime, which is not installed."
            ) from e

        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if "cuda" in str(self.cfg.device) else ["CPUExecutionProvider"])
        try:
            self.session = ort.InferenceSession(str(weights), providers=providers)
        except Exception as e:
            raise RuntimeError(
                f"Failed to create an ONNX session from '{Path(weights).name}': {e}\n"
                f"큰 모델은 '{Path(weights).name}.data' 사이드카가 함께 있어야 한다."
            ) from e

        # 세션 생성은 CUDA EP 로드에 실패해도 성공한다. 조용히 CPU 로 떨어지면
        # 가속이 아니라 감속이므로 알린다. ort.get_available_providers() 는
        # 로드에 실패한 EP 도 목록에 남기므로 실제 세션의 provider 로 판정한다.
        active = self.session.get_providers()
        if "CUDAExecutionProvider" in providers and "CUDAExecutionProvider" not in active:
            LOGGER.warning(
                f"ONNX CUDA was requested but the session fell back to {active[0]}. "
                f"Inference will be much slower. onnxruntime could not load its CUDA "
                f"libraries — see setup_cuda_libs() in lumipet/utils/checks.py."
            )

        self.embedding_size = self._onnx_embedding_size()
        imgsz = self._onnx_imgsz()
        if imgsz is not None and imgsz != self.cfg.imgsz:
            LOGGER.info(
                f"Adjusting configuration imgsz from {self.cfg.imgsz} to {imgsz} "
                f"to match the ONNX model."
            )
            self.cfg.imgsz = imgsz

        LOGGER.info(
            f"⚡ Extractor ONNX loaded: '{Path(weights).name}' "
            f"(Provider: {self.session.get_providers()[0]}, Dim: {self.embedding_size})"
        )

    def _onnx_embedding_size(self) -> int:
        """출력 shape -> 더미 추론 -> 예외 순으로 임베딩 차원을 구한다."""
        out = self.session.get_outputs()[0]
        if len(out.shape) > 1 and isinstance(out.shape[1], int):
            return int(out.shape[1])

        # 차원이 동적이면 실제로 한 번 돌려 본다. 실측 0.3초(CPU, Swin-L).
        inp = self.session.get_inputs()[0]
        side = inp.shape[2] if isinstance(inp.shape[2], int) else self.cfg.imgsz
        try:
            probe = np.zeros((1, 3, side, side), dtype=np.float32)
            result = self.session.run(None, {inp.name: probe})[0]
            return int(result.shape[1])
        except Exception as e:
            raise RuntimeError(
                f"Could not determine the embedding dimension of the ONNX model: {e}"
            ) from e

    def _onnx_imgsz(self):
        """메타데이터 -> 입력 shape -> None(cfg.imgsz 유지) 순으로 입력 크기를 구한다."""
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        raw = meta.get("imgsz")
        if raw is not None:
            try:
                return int(raw)
            except (TypeError, ValueError):
                pass
        side = self.session.get_inputs()[0].shape[2]
        return int(side) if isinstance(side, int) else None

    def _load_torch(self, weights: str) -> None:
        """timm 백본을 만들고 체크포인트가 있으면 덮어쓴다."""
        has_ckpt = bool(weights) and os.path.exists(weights)
        # 체크포인트로 덮어쓸 것이면 사전학습 가중치를 받아올 이유가 없다.
        # 실측: pretrained=True 는 1.3초와 피크 메모리 약 1.1GB 를 더 쓴다.
        self.model = timm.create_model(
            self.model_name, pretrained=not has_ckpt, num_classes=0
        )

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

        if has_ckpt:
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
                # 여기서 계속하면 백본이 랜덤 초기화 상태로 남는다.
                # pretrained=False 로 만들었으므로 폴백할 사전학습 가중치가 없다.
                # torch 의 size mismatch 메시지는 수십 줄이라 요약만 노출한다.
                first_line = str(e).strip().splitlines()[0]
                LOGGER.debug(f"Full weight-loading error: {e}")
                raise RuntimeError(
                    f"Failed to load extractor weights from '{Path(weights).name}': {first_line}\n"
                    f"백본이 랜덤 초기화 상태이므로 계속하지 않는다. "
                    f"체크포인트가 model_name='{self.model_name}' 과 맞는지 확인하라. "
                    f"(전체 메시지는 verbose=DEBUG)"
                ) from e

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
