"""tune.yaml 로드 · 검증 · 수준 변환 테스트."""
import pytest
import yaml

from lumipet_tune.config import (
    TRACKER_KEYS,
    TuneConfigError,
    check_db_labels,
    load_tune_config,
    write_template,
)

VIDEO = {"path": "/nonexistent/a.mp4", "cat": "lulu", "split": "tune"}
CONF = {"type": "float", "low": 0.3, "center": 0.45, "high": 0.6}


def _write(tmp_path, **over):
    raw = {"name": "t", "videos": [VIDEO], "factors": {"conf": CONF}}
    raw.update(over)
    p = tmp_path / "tune.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def _state_cfg(tmp_path, **over):
    factors = {
        "threshold_lock": {"type": "float", "low": 0.75, "center": 0.85, "high": 0.92},
        "gap_lock_candidate": {"type": "float", "low": 0.05, "center": 0.15, "high": 0.25},
        "gap_candidate_hysteresis": {"type": "float", "low": 0.05, "center": 0.15, "high": 0.25},
    }
    derived = {
        "threshold_candidate": "threshold_lock - gap_lock_candidate",
        "threshold_hysteresis": "threshold_candidate - gap_candidate_hysteresis",
    }
    raw = {"factors": factors, "derived": derived}
    raw.update(over)
    return _write(tmp_path, **raw)


def test_defaults_filled(tmp_path):
    cfg = load_tune_config(_write(tmp_path))
    assert cfg.responses["mis_rate"].upper == 0.05
    assert cfg.responses["miss_rate"].upper == 0.20
    assert cfg.criteria["robust_ratio"] == 0.9
    assert cfg.presence["weights"] == "yolo26x.pt"
    assert cfg.presence["conf"] == 0.15


def test_resolve_int_rounding_and_cat(tmp_path):
    p = _write(tmp_path, factors={
        "vote_window": {"type": "int", "low": 2, "center": 5, "high": 9},
        "use_multi_scale_crop": {"type": "cat", "levels": [False, True]},
    })
    cfg = load_tune_config(p)
    out = cfg.resolve({"vote_window": 0.5, "use_multi_scale_crop": 1})
    assert out["vote_window"] == 7 and isinstance(out["vote_window"], int)
    assert out["use_multi_scale_crop"] is True
    assert cfg.resolve({"vote_window": -1, "use_multi_scale_crop": -1})["use_multi_scale_crop"] is False


def test_resolve_cat_center(tmp_path):
    p = _write(tmp_path, factors={"use_multi_scale_crop": {"type": "cat", "levels": [False, True]}})
    assert load_tune_config(p).resolve({"use_multi_scale_crop": 0})["use_multi_scale_crop"] is False
    p = _write(tmp_path, factors={"use_multi_scale_crop": {"type": "cat", "levels": [False, True], "center": True}})
    assert load_tune_config(p).resolve({"use_multi_scale_crop": 0})["use_multi_scale_crop"] is True
    p = _write(tmp_path, factors={"use_multi_scale_crop": {"type": "cat", "levels": [False, True], "center": 1}})
    with pytest.raises(TuneConfigError):
        load_tune_config(p)


def test_resolve_derived_state_thresholds(tmp_path):
    cfg = load_tune_config(_state_cfg(tmp_path))
    out = cfg.resolve({"threshold_lock": 0.0, "gap_lock_candidate": 0.0, "gap_candidate_hysteresis": 0.0})
    assert out["threshold_lock"] == pytest.approx(0.85)
    assert out["threshold_candidate"] == pytest.approx(0.70)
    assert out["threshold_hysteresis"] == pytest.approx(0.55)
    assert "gap_lock_candidate" not in out and "gap_candidate_hysteresis" not in out


def test_resolve_min_bbox_expands(tmp_path):
    p = _write(tmp_path, factors={"min_bbox": {"type": "int", "low": 16, "center": 32, "high": 64}})
    out = load_tune_config(p).resolve({"min_bbox": 1})
    assert out["min_bbox_width"] == 64 and out["min_bbox_height"] == 64
    assert "min_bbox" not in out


def test_tracker_keys_from_yaml():
    assert {"track_buffer", "new_track_thresh", "match_thresh"} <= TRACKER_KEYS
    assert "tracker_type" not in TRACKER_KEYS


def test_tracker_factor_accepted(tmp_path):
    p = _write(tmp_path, factors={"track_buffer": {"type": "int", "low": 30, "center": 90, "high": 150}})
    assert load_tune_config(p).resolve({"track_buffer": 0})["track_buffer"] == 90


@pytest.mark.parametrize("key", ["k", "threshold", "faiss_nprobe", "matcher_index_type"])
def test_unread_key_rejected(tmp_path, key):
    p = _write(tmp_path, factors={key: {"type": "int", "low": 1, "center": 3, "high": 5}})
    with pytest.raises(TuneConfigError, match="5.3"):
        load_tune_config(p)


def test_fixed_allows_forbidden_but_not_unknown(tmp_path):
    load_tune_config(_write(tmp_path, fixed={"k": 1, "threshold": 0.5}))
    with pytest.raises(TuneConfigError):
        load_tune_config(_write(tmp_path, fixed={"bogus": 1}))


def test_unknown_key_rejected(tmp_path):
    p = _write(tmp_path, factors={"bogus": {"type": "float", "low": 0, "center": 1, "high": 2}})
    with pytest.raises(TuneConfigError, match="bogus"):
        load_tune_config(p)


def test_order_violation_rejected(tmp_path):
    # gap 이 음수까지 내려가면 어떤 코너에서 hysteresis >= candidate
    bad = {"type": "float", "low": -0.05, "center": 0.1, "high": 0.2}
    p = _state_cfg(tmp_path)
    raw = yaml.safe_load(p.read_text())
    raw["factors"]["gap_candidate_hysteresis"] = bad
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(TuneConfigError, match="hysteresis"):
        load_tune_config(p)


def test_low_center_high_order(tmp_path):
    p = _write(tmp_path, factors={"conf": {"type": "float", "low": 0.6, "center": 0.45, "high": 0.3}})
    with pytest.raises(TuneConfigError):
        load_tune_config(p)


def test_derived_expression_restricted(tmp_path):
    p = _state_cfg(tmp_path, derived={"threshold_candidate": "__import__('os').getcwd()"})
    with pytest.raises(TuneConfigError):
        load_tune_config(p)


def test_db_label_missing(tmp_path):
    cfg = load_tune_config(_write(tmp_path, videos=[{**VIDEO, "cat": "momo"}]))
    with pytest.raises(TuneConfigError, match="momo"):
        check_db_labels(cfg, {"lulu"})
    check_db_labels(cfg, {"momo"})


def test_template_loads(tmp_path):
    dest = tmp_path / "tune.yaml"
    write_template(dest)
    cfg = load_tune_config(dest)
    assert cfg.videos and cfg.factors
    assert cfg.videos[0].present is None or isinstance(cfg.videos[0].present, list)
