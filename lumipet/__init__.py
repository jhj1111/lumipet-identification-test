__version__ = '0.1.0'
__author__ = 'jhj1111'

import importlib
from typing import TYPE_CHECKING

MODELS = (
    "ReIdModel",
    "YoloModel",
    "MegaDesExtractorModel",
    "KnnMatcher", "FaissMatcher"
)

_FACADE = ("ReID", "IdentitySummary")

__all__ = (
    "__version__",
    "__author__",
    *MODELS,
    *_FACADE,
)

if TYPE_CHECKING:
    # Enable hints for type checkers
    from lumipet.models import ReIdModel, YoloModel, MegaDesExtractorModel
    from lumipet.api import ReID, IdentitySummary

def __getattr__(name: str):
    """Lazy-import model classes and the facade on first access."""
    if name in MODELS:
        return getattr(importlib.import_module("lumipet.models"), name)
    if name in _FACADE:
        return getattr(importlib.import_module("lumipet.api"), name)
    raise AttributeError(f"module {__name__} has no attribute {name}")

def __dir__():
    """Extend dir() to include lazily available model names for IDE autocompletion."""
    return sorted(set(globals()) | set(MODELS) | set(_FACADE))

if __name__ == "__main__":
    print(__version__)
