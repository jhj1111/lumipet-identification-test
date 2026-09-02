import pytest
import numpy as np
from lumipet.models.matcher.faiss import FaissMatcher
from lumipet.container import build_matcher
from lumipet.core.config import Config

def test_faiss_matcher_flat():
    np.random.seed(42)
    matcher = FaissMatcher(threshold=0.1)
    embeddings = np.random.randn(20, 128).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    labels = [f"cat_{i%5}" for i in range(20)]

    matcher.fit(embeddings, labels)
    res = matcher.match(embeddings[0])
    assert res.is_known is True
    assert res.cat_id == "cat_0"

def test_faiss_matcher_ivfflat():
    np.random.seed(42)
    cfg = Config(matcher_index_type="ivfflat", faiss_min_ivf_vectors=10, faiss_nlist=4, faiss_nprobe=4)
    matcher = FaissMatcher(threshold=0.1, cfg=cfg)

    embeddings = np.random.randn(50, 128).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    labels = [f"cat_{i%5}" for i in range(50)]

    matcher.fit(embeddings, labels)
    res = matcher.match(embeddings[0])
    assert res.is_known is True
    assert res.cat_id == "cat_0"

def test_faiss_matcher_hnsw():
    np.random.seed(42)
    cfg = Config(matcher_index_type="hnsw", faiss_hnsw_m=16)
    matcher = FaissMatcher(threshold=0.1, cfg=cfg)

    embeddings = np.random.randn(30, 128).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    labels = [f"cat_{i%5}" for i in range(30)]

    matcher.fit(embeddings, labels)
    res = matcher.match(embeddings[0])
    assert res.is_known is True
    assert res.cat_id == "cat_0"

def test_faiss_matcher_ivf_fallback():
    np.random.seed(42)
    cfg = Config(matcher_index_type="ivfflat", faiss_min_ivf_vectors=100)
    matcher = FaissMatcher(threshold=0.5, cfg=cfg)

    embeddings = np.random.randn(20, 128).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    labels = [f"cat_{i%5}" for i in range(20)]

    matcher.fit(embeddings, labels)
    assert matcher.actual_index_type == "flat"

def test_faiss_matcher_unfitted_and_empty():
    matcher = FaissMatcher(threshold=0.7)
    res = matcher.match(np.zeros(128, dtype=np.float32))
    assert res.is_known is False
    assert res.cat_id == "Unknown"

    # Empty fit
    matcher.fit(np.empty((0, 128), dtype=np.float32), [])
    assert matcher.is_fitted is False

def test_faiss_matcher_build_container():
    cfg = Config(matcher_type="faiss", matcher_index_type="hnsw", threshold=0.8)
    matcher = build_matcher(cfg)
    assert isinstance(matcher, FaissMatcher)
    assert matcher.threshold == 0.8
    assert matcher.cfg.matcher_index_type == "hnsw"

def test_faiss_matcher_unknown_threshold():
    matcher = FaissMatcher(threshold=0.99)
    emb1 = np.ones((1, 128), dtype=np.float32)
    emb1 /= np.linalg.norm(emb1)
    emb2 = -np.ones((1, 128), dtype=np.float32)
    emb2 /= np.linalg.norm(emb2)

    matcher.fit(emb1, ["cat_A"])
    res = matcher.match(emb2[0])
    assert res.is_known is False
    assert res.cat_id == "Unknown"
