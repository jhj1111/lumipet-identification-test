import copy

import pytest

from lumipet.core.config import Config, get_config


def test_overrides_applied():
    from lumipet import ReID
    r = ReID(epochs=20, arcface_margin=0.0)
    assert r.cfg.epochs == 20
    assert r.cfg.arcface_margin == 0.0


def test_unknown_override_raises():
    from lumipet import ReID
    with pytest.raises(TypeError):
        ReID(arcface_margn=0.0)          # 오타


def test_instances_own_independent_config():
    from lumipet import ReID
    a = ReID(epochs=20)
    b = ReID(epochs=5)
    assert a.cfg.epochs == 20
    assert b.cfg.epochs == 5


def test_cfg_instance_is_deep_copied():
    from lumipet import ReID
    base = Config()
    r = ReID(base, epochs=99)
    assert r.cfg is not base
    assert base.epochs != 99


def test_cfg_path_argument(tmp_path):
    from lumipet import ReID
    p = tmp_path / "probe.yaml"
    p.write_text("epochs: 7\nbatch_size: 8\n")
    r = ReID(str(p))
    assert r.cfg.epochs == 7
    assert r.cfg.batch_size == 8


def test_global_config_untouched():
    from lumipet import ReID
    before = copy.deepcopy(get_config())
    ReID(epochs=123)
    assert get_config().epochs == before.epochs


def test_detector_and_matcher_receive_instance_cfg():
    """파사드가 만든 부품이 전역이 아니라 인스턴스 cfg 를 들고 있어야 한다."""
    from lumipet.container import build_detector, build_matcher

    cfg = Config(detector_weights="weights/yolo26n.pt", matcher_type="knn", k=7, threshold=0.33)

    matcher = build_matcher(cfg)
    assert matcher.cfg is cfg
    assert matcher.k == 7

    detector = build_detector(cfg)
    assert detector.cfg is cfg


def _seed_db(tmp_path):
    """임베딩 2개짜리 개체와 1개짜리 개체를 심는다."""
    import numpy as np
    from lumipet.models.extractor import EmbeddingStore

    db = tmp_path / "probe.db"
    store = EmbeddingStore(str(db))
    store.add(np.ones(8, dtype=np.float32), "Nabi", "a.jpg", "h1", model_name="m")
    store.add(np.ones(8, dtype=np.float32), "Nabi", "b.jpg", "h2", model_name="m")
    store.add(np.ones(8, dtype=np.float32), "Mimi", "c.jpg", "h3", model_name="m")
    store.close()
    return str(db)


def test_identities_merges_counts_and_profiles(tmp_path):
    from lumipet import ReID
    from lumipet.core.quality import StatusLevel

    r = ReID(db_path=_seed_db(tmp_path))
    rows = {s.label: s for s in r.identities()}
    assert set(rows) == {"Nabi", "Mimi"}
    assert rows["Nabi"].embedding_count == 2
    assert rows["Mimi"].embedding_count == 1
    # 프로필은 항상 존재한다. 미검사면 UNCHECKED 다.
    assert rows["Nabi"].profile.status_level == StatusLevel.UNCHECKED


def test_inspect_returns_unchecked_report_for_missing_label(tmp_path):
    from lumipet import ReID
    from lumipet.core.quality import StatusLevel

    r = ReID(db_path=_seed_db(tmp_path))
    rep = r.inspect("NoSuchCat")
    assert rep is not None
    assert rep.label == "NoSuchCat"
    assert rep.status_level == StatusLevel.UNCHECKED


def test_delete_returns_count(tmp_path):
    from lumipet import ReID
    r = ReID(db_path=_seed_db(tmp_path))
    assert r.delete("Nabi") == 2
    assert {s.label for s in r.identities()} == {"Mimi"}


def test_identities_builds_no_model(tmp_path, monkeypatch):
    """조회 경로가 torch 모델을 올리면 지연 생성의 이득이 사라진다."""
    import lumipet.container as container

    calls = []
    monkeypatch.setattr(container, "build_extractor", lambda *a, **k: calls.append("ext"))
    monkeypatch.setattr(container, "build_detector", lambda *a, **k: calls.append("det"))
    monkeypatch.setattr(container, "build_matcher", lambda *a, **k: calls.append("mat"))

    from lumipet import ReID
    r = ReID(db_path=_seed_db(tmp_path))
    r.identities()
    r.inspect("Nabi")
    assert calls == []


def test_train_builds_extractor_only(monkeypatch):
    """학습에는 검출기도 매처도 필요 없다."""
    import lumipet.container as container

    class _Ext:
        def train(self): return {"ok": True}

    made = []
    monkeypatch.setattr(container, "build_extractor", lambda cfg: (made.append("ext"), _Ext())[1])
    monkeypatch.setattr(container, "build_detector", lambda cfg: made.append("det"))
    monkeypatch.setattr(container, "build_matcher", lambda cfg: made.append("mat"))

    from lumipet import ReID
    assert ReID().train() == {"ok": True}
    assert made == ["ext"]


def test_predict_prefers_argument_over_cfg_source():
    from lumipet import ReID

    seen = {}

    class _Pipe:
        def predict(self, source, streaming=None):
            seen["source"] = source
            return "done"

    r = ReID(source="from_cfg")
    r._pipeline = _Pipe()
    assert r.predict() == "done"
    assert seen["source"] == "from_cfg"
    assert r.predict("from_arg") == "done"
    assert seen["source"] == "from_arg"


def test_init_preloads_cuda_libs(monkeypatch):
    """ONNX 세션은 파사드를 거쳐 만들어진다. CUDA 라이브러리 선행 로드도 여기가 맞다.

    CLI 에만 있으면 `from lumipet import ReID` 경로가 덮이지 않는다.
    """
    import lumipet.utils.checks as checks
    from lumipet import ReID

    called = []
    monkeypatch.setattr(checks, "setup_cuda_libs", lambda: called.append("cuda"))
    ReID(verbose="ERROR")
    assert called == ["cuda"]
