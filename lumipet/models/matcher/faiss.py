import numpy as np
import faiss
from typing import List, Optional, Any
from lumipet.models.matcher.model import BaseMatcher
from lumipet.core.types import MatchResult

class FaissMatcher(BaseMatcher):
    """
    High-performance CPU Matcher using FAISS supporting FlatIP, IVFFlat, and HNSWFlat.
    """
    def __init__(self, threshold: float = 0.7, cfg: Optional[Any] = None):
        super().__init__(threshold=threshold, cfg=cfg)
        self.index = None
        self.labels: List[str] = []
        self.is_fitted = False
        self.actual_index_type = "flat"

    def fit(self, embeddings: np.ndarray, labels: List[str]):
        if len(embeddings) == 0:
            self.index = None
            self.labels = []
            self.is_fitted = False
            return

        if len(embeddings) != len(labels):
            raise ValueError(f"Embeddings count ({len(embeddings)}) does not match labels count ({len(labels)}).")

        d = embeddings.shape[1]
        embeddings_f32 = np.ascontiguousarray(embeddings.astype('float32'))

        index_type = getattr(self.cfg, "matcher_index_type", "flat").lower()
        min_ivf_vecs = getattr(self.cfg, "faiss_min_ivf_vectors", 100)
        num_vecs = len(embeddings_f32)

        # Decide actual index type with safety fallbacks
        if index_type == "ivfflat" and num_vecs < min_ivf_vecs:
            actual_type = "flat"
        else:
            actual_type = index_type
        self.actual_index_type = actual_type

        if actual_type == "ivfflat":
            nlist = getattr(self.cfg, "faiss_nlist", 32)
            nlist = min(nlist, max(1, num_vecs // 4))
            quantizer = faiss.IndexFlatIP(d)
            self.index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
            self.index.train(embeddings_f32)
            self.index.add(embeddings_f32)
            nprobe = getattr(self.cfg, "faiss_nprobe", 4)
            self.index.nprobe = min(nprobe, nlist)

        elif actual_type == "hnsw":
            hnsw_m = getattr(self.cfg, "faiss_hnsw_m", 32)
            self.index = faiss.IndexHNSWFlat(d, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            self.index.add(embeddings_f32)

        else:  # "flat" fallback
            self.index = faiss.IndexFlatIP(d)
            self.index.add(embeddings_f32)

        self.labels = labels
        self.is_fitted = True

    def match(self, query_embedding: np.ndarray) -> MatchResult:
        if not self.is_fitted or self.index is None:
            return MatchResult(cat_id="Unknown", similarity=0.0, is_known=False)

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        query_f32 = np.ascontiguousarray(query_embedding.astype('float32'))
        
        # Fetch dynamic K from config
        K = int(getattr(self.cfg, "k", 5))
        K = min(K, len(self.labels))
        if K <= 0:
            K = 1

        similarities, indices = self.index.search(query_f32, K)
        
        # KNN Voting logic
        votes = {}
        for i in range(K):
            idx = indices[0][i]
            if idx < 0 or idx >= len(self.labels):
                continue
            sim = float(similarities[0][i])
            label: str = self.labels[idx]

            if label not in votes:
                votes[label] = {"count": 0, "sum_sim": 0.0}
            votes[label]["count"] += 1
            votes[label]["sum_sim"] += sim

        if not votes:
            return MatchResult(cat_id="Unknown", similarity=0.0, is_known=False)

        # Find label with highest accumulated similarity score
        best_label = "Unknown"
        best_score = -float('inf')
        best_avg_sim = 0.0

        for label, info in votes.items():
            avg_sim = info["sum_sim"] / info["count"]
            score = info["sum_sim"]
            if score > best_score:
                best_score = score
                best_label = label
                best_avg_sim = avg_sim

        is_known = best_avg_sim >= self.threshold_for(best_label)
        cat_id = best_label if is_known else "Unknown"

        return MatchResult(cat_id=cat_id, similarity=float(best_avg_sim), is_known=is_known)
