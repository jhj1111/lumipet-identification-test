import importlib
from typing import TYPE_CHECKING

from .model import MegaDesExtractorModel

__all__ = "MegaDesExtractorModel", "MegaDesExtractorTrainer"

if TYPE_CHECKING:
    from .train import MegaDesExtractorTrainer


def __getattr__(name: str):
    """Trainer는 접근 시점에 import한다.

    train.py 가 wildlife-tools(train extra)를 요구하므로 여기서 즉시 import하면
    추론만 하는 설치 환경에서도 학습 의존성이 필요해진다.
    """
    if name == "MegaDesExtractorTrainer":
        return importlib.import_module(".train", __name__).MegaDesExtractorTrainer
    raise AttributeError(f"module {__name__} has no attribute {name}")
