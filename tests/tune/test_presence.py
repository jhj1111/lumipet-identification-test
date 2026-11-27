"""기준 검출 · 등장 구간 테스트 (fps 10 기준)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from lumipet_tune import presence
from lumipet_tune.config import Video
from lumipet_tune.presence import (
    Presence,
    contact_sheet,
    detect_presence,
    intervals_from_hits,
    load_presence,
    save_presence,
)

SETTINGS = {"weights": "yolo26x.pt", "conf": 0.15, "fill_gap_s": 1.0, "min_segment_s": 0.5}


def _hits(n, *true_ranges):
    h = np.zeros(n, dtype=bool)
    for a, b in true_ranges:
        h[a:b] = True
    return h


def test_fill_short_gap():
    h = _hits(40, (0, 20), (25, 40))
    assert intervals_from_hits(h, 10, 1.0, 0.5) == [(0, 40)]


def test_keep_long_gap():
    h = _hits(50, (0, 20), (35, 50))
    assert intervals_from_hits(h, 10, 1.0, 0.5) == [(0, 20), (35, 50)]


def test_drop_short_segment():
    h = _hits(60, (0, 20), (40, 43))
    assert intervals_from_hits(h, 10, 1.0, 0.5) == [(0, 20)]


def test_fill_before_drop():
    # 3프레임 조각 둘 + 2프레임 끊김 → 채우면 8프레임(0.8초) 으로 남는다
    h = _hits(30, (0, 3), (5, 8))
    assert intervals_from_hits(h, 10, 1.0, 0.5) == [(0, 8)]


def test_no_hits():
    assert intervals_from_hits(np.zeros(20, dtype=bool), 10, 1.0, 0.5) == []


def _fake_video(path, n=30, fps=10.0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), (i * 8) % 255, dtype=np.uint8))
    w.release()


def test_manual_overrides(tmp_path, monkeypatch):
    vp = tmp_path / "a.mp4"
    _fake_video(vp)

    def boom(*a, **k):
        raise AssertionError("검출기가 호출되면 안 된다")

    monkeypatch.setattr(presence, "_load_detector", boom)
    v = Video(path=str(vp), cat="x", split="train", present=[(1.0, 2.5)])
    p = detect_presence(v, SETTINGS)
    assert p.intervals == [(10, 25)]
    assert p.source == "manual"
    assert p.n_frames == 30
    assert p.T_frames == 15
    assert p.T_seconds == pytest.approx(1.5)
    assert p.mask().sum() == 15 and len(p.mask()) == 30


def test_manual_clipped_and_merged(tmp_path):
    vp = tmp_path / "a.mp4"
    _fake_video(vp)
    v = Video(path=str(vp), cat="x", split="train", present=[(0.0, 1.0), (0.5, 2.0), (2.5, 9.0)])
    p = detect_presence(v, SETTINGS)
    assert p.intervals == [(0, 20), (25, 30)]


def test_auto_uses_detector(tmp_path, monkeypatch):
    vp = tmp_path / "a.mp4"
    _fake_video(vp)

    class R:
        def __init__(self, n):
            self.boxes = [0] * n

    calls = {}

    def fake_loader(weights):
        calls["weights"] = weights

        def run(path, **kw):
            calls["kw"] = kw
            return iter([R(1 if 5 <= i < 25 else 0) for i in range(30)])

        return run

    monkeypatch.setattr(presence, "_load_detector", fake_loader)
    v = Video(path=str(vp), cat="x", split="train", present=None)
    p = detect_presence(v, SETTINGS)
    assert p.source == "auto"
    assert p.intervals == [(5, 25)]
    assert calls["weights"] == "yolo26x.pt"
    assert calls["kw"]["classes"] == [15] and calls["kw"]["conf"] == 0.15
    assert calls["kw"]["stream"] is True


def test_roundtrip_json(tmp_path):
    p = Presence("a.mp4", 10.0, 30, [(0, 8), (12, 20)], "auto", "abc123")
    f = tmp_path / "p.json"
    save_presence(p, f)
    assert load_presence(f) == p


def test_settings_hash_changes_with_conf(tmp_path):
    vp = tmp_path / "a.mp4"
    _fake_video(vp)
    v = Video(path=str(vp), cat="x", split="train", present=[(1.0, 2.0)])
    a = detect_presence(v, SETTINGS)
    b = detect_presence(v, {**SETTINGS, "conf": 0.3})
    assert a.settings_hash != b.settings_hash
    assert len(a.settings_hash) == 12
    assert a.settings_hash == detect_presence(v, SETTINGS).settings_hash


def test_contact_sheet_png(tmp_path):
    vp = tmp_path / "a.mp4"
    _fake_video(vp)
    p = Presence(str(vp), 10.0, 30, [(0, 10), (15, 30)], "auto", "h")
    out = tmp_path / "sheet.png"
    contact_sheet(p, str(vp), out)
    assert out.exists() and out.stat().st_size > 0


def test_contact_sheet_empty(tmp_path):
    vp = tmp_path / "a.mp4"
    _fake_video(vp)
    p = Presence(str(vp), 10.0, 30, [], "auto", "h")
    out = tmp_path / "sheet.png"
    contact_sheet(p, str(vp), out)
    assert out.exists()


def test_missing_video_raises(tmp_path):
    v = Video(path=str(tmp_path / "none.mp4"), cat="x", split="train", present=[(0.0, 1.0)])
    with pytest.raises(FileNotFoundError, match="none.mp4"):
        detect_presence(v, SETTINGS)


def test_unreadable_video_raises(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    v = Video(path=str(bad), cat="x", split="train", present=[(0.0, 1.0)])
    with pytest.raises(ValueError, match="bad.mp4"):
        detect_presence(v, SETTINGS)


def test_n_frames_is_exact_even_if_header_lies(tmp_path, monkeypatch):
    vp = tmp_path / "a.mp4"
    _fake_video(vp, n=30)
    real = cv2.VideoCapture

    class Lying:
        def __init__(self, *a):
            self._c = real(*a)

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 999.0
            return self._c.get(prop)

        def __getattr__(self, k):
            return getattr(self._c, k)

    monkeypatch.setattr(presence.cv2, "VideoCapture", Lying)
    v = Video(path=str(vp), cat="x", split="train", present=[(0.0, 50.0)])
    p = detect_presence(v, SETTINGS)
    assert p.n_frames == 30
    assert p.intervals == [(0, 30)]


def test_contact_sheet_no_global_state(tmp_path):
    import matplotlib

    vp = tmp_path / "a.mp4"
    _fake_video(vp)
    before = dict(matplotlib.rcParams)
    backend = matplotlib.get_backend()
    contact_sheet(Presence(str(vp), 10.0, 30, [(0, 10)], "auto", "h"), str(vp), tmp_path / "s.png")
    assert matplotlib.rcParams["font.family"] == before["font.family"]
    assert matplotlib.get_backend() == backend
