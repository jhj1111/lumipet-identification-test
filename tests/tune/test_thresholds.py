"""개체별 임계값 메모리 재계산 테스트."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from lumipet.core.quality import RegistrationQualityInspector
from lumipet.models.extractor.embedding import EmbeddingStore
from lumipet.models.extractor.model import ExtractorModel
from lumipet_tune.thresholds import identity_thresholds

MODEL = "m"
LABELS = ["a", "b", "c"]


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def store(tmp_path):
    """3개체 x 5장. 개체마다 다른 축 주변에 모여 서로 분리된다."""
    rng = np.random.default_rng(0)
    s = EmbeddingStore(str(tmp_path / "db.db"))
    for li, label in enumerate(LABELS):
        for i in range(5):
            v = np.full(8, 0.02)
            v[li] = 1.0
            v = _unit(v + rng.normal(0, 0.05, 8))
            s.add(v, label, image_path=f"{label}{i}.jpg", image_hash=f"{label}{i}",
                  model_name=MODEL,
                  quality_meta=dict(blur_score=100.0, crop_w=200, crop_h=200,
                                    aspect_ratio=1.0, det_conf=0.9, quality_score=80.0))
    s.conn.commit()
    return s


def _sha(store):
    store.conn.commit()
    return hashlib.sha1(store.db_path.read_bytes()).hexdigest()


def test_matches_stored_profile(store):
    insp = RegistrationQualityInspector(identity_threshold_ratio=0.6)
    fake = SimpleNamespace(store=store, cfg=SimpleNamespace(model_name=MODEL),
                           quality_inspector=insp)
    for label in LABELS:
        ExtractorModel._evaluate_and_save_profile(fake, label)
    stored = store.get_identity_thresholds()
    assert set(stored) == set(LABELS)

    got = identity_thresholds(store, MODEL, insp, 0.6)
    assert set(got) == set(stored)
    for k, v in stored.items():
        assert got[k] == pytest.approx(v, abs=1e-6)


def test_ratio_moves_threshold_monotonic(store):
    insp = RegistrationQualityInspector()
    lo = identity_thresholds(store, MODEL, insp, 0.2)
    hi = identity_thresholds(store, MODEL, insp, 0.8)
    assert set(lo) == set(LABELS)
    for k in LABELS:
        assert lo[k] < hi[k]


def test_does_not_write(store):
    insp = RegistrationQualityInspector()
    before_t = store.get_identity_thresholds()
    before_h = _sha(store)
    identity_thresholds(store, MODEL, insp, 0.5)
    assert store.get_identity_thresholds() == before_t
    assert _sha(store) == before_h


def test_inspector_ratio_restored(store):
    insp = RegistrationQualityInspector(identity_threshold_ratio=0.8)
    identity_thresholds(store, MODEL, insp, 0.3)
    assert insp.identity_threshold_ratio == 0.8


def test_ratio_restored_on_error(store):
    insp = RegistrationQualityInspector(identity_threshold_ratio=0.8)
    insp.evaluate_identity = lambda **kw: (_ for _ in ()).throw(RuntimeError("x"))
    with pytest.raises(RuntimeError):
        identity_thresholds(store, MODEL, insp, 0.3)
    assert insp.identity_threshold_ratio == 0.8


def test_unknown_model_gives_empty(store):
    insp = RegistrationQualityInspector()
    assert identity_thresholds(store, "other", insp, 0.5) == {}
