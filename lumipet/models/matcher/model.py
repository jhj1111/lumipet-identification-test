from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import numpy as np

from lumipet.core.config import get_config
from lumipet.core.types import MatchResult

class BaseMatcher(ABC):
    """
    Abstract Base Class for Embedding Matchers.
    """
    def __init__(self, threshold: float = 0.7, cfg = None):
        self.cfg = cfg or get_config()
        self.threshold = threshold
        self.labels: List[str] = []
        self.embeddings = None
        self.identity_thresholds: Dict[str, float] = {}

    def set_identity_thresholds(self, thresholds: Optional[Dict[str, float]]) -> None:
        """개체별 수락 임계값을 등록한다. 없는 개체는 전역 threshold 를 쓴다.

        전역 상수 하나로는 개체마다 다른 점수 스케일을 감당하지 못한다.
        근거: dev/notes/2026-08-22-similarity-diagnosis.md
        """
        self.identity_thresholds = dict(thresholds or {})

    def threshold_for(self, label: str) -> float:
        """해당 개체의 임계값. 등록된 값이 없으면 전역 임계값으로 되돌아간다."""
        return self.identity_thresholds.get(label, self.threshold)

    @abstractmethod
    def fit(self, embeddings: np.ndarray, labels: List[str]):
        """Load embeddings and labels into the matcher."""
        pass

    @abstractmethod
    def match(self, query_embedding: np.ndarray) -> MatchResult:
        """Find the best match for a query embedding."""
        pass

    def match_batch(self, query_embeddings: np.ndarray) -> List[MatchResult]:
        """Match a batch of query embeddings."""
        return [self.match(q) for q in query_embeddings]
