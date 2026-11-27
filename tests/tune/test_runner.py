"""실행기 · runs.csv 테스트 (가짜 ReID)."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import lumipet
from lumipet_tune import runner as runner_mod
from lumipet_tune.config import TRACKER_KEYS as CONFIG_TRACKER_KEYS
from lumipet_tune.config import TuneConfig, Video
from lumipet_tune.presence import Presence
from lumipet_tune.runner import (
    TRACKER_KEYS,
    RunConflictError,
    Runner,
    load_runs,
    reset_tracker,
    settings_hash,
    split_settings,
    write_tracker_yaml,
)
from tests.tune.fakes import FakePredictor, FakeReID

BASE = Path(lumipet.__file__).parent / "cfg" / "trackers" / "fasttrack.yaml"


def test_tracker_keys_reexported():
    assert TRACKER_KEYS is CONFIG_TRACKER_KEYS


def test_split_settings():
    cfg_part, trk, ratio = split_settings(
        {"track_buffer": 30, "identity_threshold_ratio": 0.8, "conf": 0.3}
    )
    assert cfg_part == {"conf": 0.3}
    assert trk == {"track_buffer": 30}
    assert ratio == 0.8
    assert split_settings({"conf": 0.3})[2] is None


def test_tracker_yaml_overrides(tmp_path):
    dest = write_tracker_yaml(BASE, {"track_buffer": 30}, tmp_path / "t" / "x.yaml")
    base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    new = yaml.safe_load(dest.read_text(encoding="utf-8"))
    assert new["track_buffer"] == 30
    assert {k: v for k, v in new.items() if k != "track_buffer"} == {
        k: v for k, v in base.items() if k != "track_buffer"
    }


def test_reset_tracker():
    reid = FakeReID()
    reset_tracker(reid.detector.model)
    assert reid.detector.model.reset_calls == 1
    assert reid.detector.model.predictor is None


def test_settings_hash_stable():
    assert settings_hash({"a": 1, "b": 2}) == settings_hash({"b": 2, "a": 1})
    assert settings_hash({"a": 1}) != settings_hash({"a": 2})
    assert len(settings_hash({"a": 1})) == 12


def _presence(path, n=10):
    return Presence(video=path, fps=10.0, n_frames=n, intervals=[(0, n)], source="auto",
                    settings_hash="h")


def _frames(label, known=True, n=10):
    return [[(1, label, known)] for _ in range(n)]


@pytest.fixture
def env(tmp_path, monkeypatch):
    vids = [Video(path="a.mp4", cat="tom"), Video(path="b.mp4", cat="tom", split="confirm")]
    tcfg = TuneConfig(name="t", videos=vids, fixed={}, run_root=tmp_path)
    reid = FakeReID({"a.mp4": _frames("tom"), "b.mp4": _frames("kim")})
    pres = {v.path: _presence(v.path) for v in vids}
    monkeypatch.setattr(runner_mod, "identity_thresholds", lambda *a, **k: {"tom": 0.5})
    r = Runner(reid, tcfg, tmp_path / "out", predictor_factory=FakePredictor)
    return SimpleNamespace(reid=reid, runner=r, vids=vids, pres=pres, tcfg=tcfg, out=tmp_path / "out")


def test_rows_written_with_counts(env):
    rows = env.runner.run("r1", "screen", {"conf": 0.3}, env.vids, env.pres, 1)
    assert len(rows) == 2
    df = load_runs(env.out / "runs.csv")
    for col in ["T_frames", "mis_frames", "miss_unknown_frames", "conf", "sec", "weights_md5",
                "db_md5", "presence_hash", "git_commit", "timestamp", "settings_hash"]:
        assert col in df.columns
    assert list(df["T_frames"]) == [10, 10]
    assert list(df["mis_frames"]) == [0, 10]
    assert (env.out / "summaries" / "r1" / "a.csv").exists()


def test_reset_tracker_called_per_video(env):
    env.runner.run("r1", "screen", {"conf": 0.3}, env.vids, env.pres, 1)
    assert env.reid.detector.model.reset_calls == 2
    # predict 진입 시점에 yolo.predictor 는 None 이어야 한다
    assert [s["yolo_predictor"] for s in env.reid.seen] == [None, None]


def test_thresholds_set_after_predictor_built(env):
    env.runner.run("r1", "screen", {"identity_threshold_ratio": 0.8}, env.vids[:1], env.pres, 1)
    order = [e for e in env.reid.log if e in ("ReIdPredictor()", "set_identity_thresholds", "predict")]
    assert order == ["ReIdPredictor()", "set_identity_thresholds", "predict"]
    assert env.reid.matcher.thresholds == {"tom": 0.5}


def test_thresholds_untouched_without_ratio(env):
    env.runner.run("r1", "screen", {"conf": 0.3}, env.vids[:1], env.pres, 1)
    assert "set_identity_thresholds" not in env.reid.log


def test_cfg_restored_after_run(env):
    before = dict(vars(env.reid.cfg))
    env.runner.run("r1", "screen", {"conf": 0.3, "track_buffer": 30}, env.vids, env.pres, 1)
    assert env.reid.seen[0]["cfg"]["conf"] == 0.3
    assert env.reid.seen[0]["cfg"]["show"] is False
    assert env.reid.seen[0]["cfg"]["save"] is False
    assert Path(env.reid.seen[0]["cfg"]["tracker"]).parent == env.out / "trackers"
    assert vars(env.reid.cfg) == before


def test_cfg_restored_on_error(env):
    before = dict(vars(env.reid.cfg))

    def boom(*a, **k):
        raise RuntimeError("x")

    env.reid.pipeline.predict = boom
    with pytest.raises(RuntimeError):
        env.runner.run("r1", "screen", {"conf": 0.3}, env.vids, env.pres, 1)
    assert vars(env.reid.cfg) == before


def test_no_tracker_yaml_without_tracker_keys(env):
    env.runner.run("r1", "screen", {"conf": 0.3}, env.vids[:1], env.pres, 1)
    assert not (env.out / "trackers").exists()
    assert env.reid.seen[0]["cfg"]["tracker"].endswith("fasttrack.yaml")


def test_resume_skips_same_hash(env):
    env.runner.run("r1", "screen", {"conf": 0.3}, env.vids, env.pres, 1)
    n = len(env.reid.seen)
    rows = env.runner.run("r1", "screen", {"conf": 0.3}, env.vids, env.pres, 1)
    assert len(env.reid.seen) == n
    assert len(rows) == 2 and rows[0]["T_frames"] == 10
    assert len(load_runs(env.out / "runs.csv")) == 2


def test_resume_partial(env):
    env.runner.run("r1", "screen", {"conf": 0.3}, env.vids[:1], env.pres, 1)
    rows = env.runner.run("r1", "screen", {"conf": 0.3}, env.vids, env.pres, 1)
    assert len(rows) == 2
    assert len(env.reid.seen) == 2
    assert len(load_runs(env.out / "runs.csv")) == 2


def test_resume_conflict_raises(env):
    env.runner.run("r1", "screen", {"conf": 0.3}, env.vids, env.pres, 1)
    with pytest.raises(RunConflictError):
        env.runner.run("r1", "screen", {"conf": 0.4}, env.vids, env.pres, 1)
    assert issubclass(RunConflictError, ValueError)


def test_new_setting_columns_rewrite_header(env):
    env.runner.run("r1", "screen", {"conf": 0.3}, env.vids, env.pres, 1)
    env.runner.run("r2", "screen", {"conf": 0.3, "vote_window": 7}, env.vids, env.pres, 2)
    df = load_runs(env.out / "runs.csv")
    assert len(df) == 4
    assert list(df["run_id"]) == ["r1", "r1", "r2", "r2"]
    assert df["vote_window"].isna().tolist() == [True, True, False, False]
    assert list(df["T_frames"]) == [10] * 4


def test_resume_conflict_when_fixed_changes(env):
    env.runner.run("r1", "screen", {"conf": 0.3}, env.vids, env.pres, 1)
    env.tcfg.fixed = {"vote_window": 9}
    with pytest.raises(RunConflictError):
        env.runner.run("r1", "screen", {"conf": 0.3}, env.vids, env.pres, 1)


def test_cfg_tracker_mutated_by_predict_is_restored(env):
    before = dict(vars(env.reid.cfg))
    orig = env.reid.pipeline.predict

    def mutate(*a, **k):
        env.reid.cfg.tracker = "/somewhere/else.yaml"
        return orig(*a, **k)

    env.reid.pipeline.predict = mutate
    env.runner.run("r1", "screen", {"conf": 0.3}, env.vids, env.pres, 1)
    assert vars(env.reid.cfg) == before


def test_missing_base_tracker_clear_error(env):
    with pytest.raises(FileNotFoundError, match="nope"):
        env.runner.run("r1", "screen", {"track_buffer": 30, "tracker": "nope_tracker_xyz"},
                       env.vids, env.pres, 1)
    assert env.reid.cfg.tracker.endswith("fasttrack.yaml")


def test_load_runs_keeps_none_names(env, tmp_path):
    env.vids[0].cat = "None"
    env.reid.frames["a.mp4"] = _frames("None")
    env.runner.run("r1", "screen", {"conf": 0.3}, env.vids[:1], env.pres, 1)
    assert load_runs(env.out / "runs.csv")["cat"].tolist() == ["None"]


def test_new_predictor_per_video_and_threshold_args(env, monkeypatch):
    calls = []
    monkeypatch.setattr(runner_mod, "identity_thresholds",
                        lambda store, model, insp, ratio: calls.append((model, ratio)) or {})
    env.runner.run("r1", "screen", {"identity_threshold_ratio": 0.8}, env.vids, env.pres, 1)
    preds = [s["pipeline_predictor"] for s in env.reid.seen]
    assert len(preds) == 2 and preds[0] is not preds[1]
    assert calls == [("m", 0.8)] * 2
