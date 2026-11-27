"""lumipet_tune.surface 테스트: 반응표면 적합 · 만족도 · 파레토 · 추천 (스펙 §6.4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from lumipet_tune.config import Response
from lumipet_tune.design import rsm_design
from lumipet_tune.surface import composite, desirability, fit_surface, pareto_front, recommend

FACTORS = ["x1", "x2"]
N_VIDEOS = 6


def _quad_mis(x1, x2):
    return -3.0 + 0.8 * (x1 - 0.3) ** 2 + 0.8 * (x2 + 0.2) ** 2


def _quad_miss(x1, x2):
    return -1.5 + 0.8 * (x1 - 0.3) ** 2 + 0.8 * (x2 + 0.2) ** 2


def _wave(x1, x2):
    return -2.0 + 1.5 * np.sin(np.pi * (x1 + 0.5)) * np.sin(np.pi * (x2 + 0.5))


class _World:
    """영상 효과 α_v · 영상 길이 T_v 가 고정된 합성 세계.

    관측 비율 y ~ Beta(평균 p, 분산 φ·p(1−p)/T) — 준이항 GLM 의 분산 가정과 같은 형태의 과산포.
    """

    def __init__(self, etas, seed=0, video_sd=0.2, phi=3.0, run_sd=0.0):
        rng = np.random.default_rng(seed)
        self.run_sd = run_sd  # 실행 하나의 영상 전부에 공통인 로짓 편차의 SD
        self.etas = etas  # 반응 → f(x1, x2) (로짓 척도)
        self.alpha = rng.normal(0.0, video_sd, N_VIDEOS)
        self.T = rng.integers(400, 900, N_VIDEOS).astype(float)
        self.phi = phi
        self.videos = [f"v{v}" for v in range(N_VIDEOS)]

    def p(self, response, x1, x2):
        """영상별 참 비율 (len V)."""
        return expit(self.etas[response](x1, x2) + self.alpha)

    def true_mean(self, response, x1, x2):
        return float(self.p(response, x1, x2).mean())

    def draw(self, response, x1, x2, rng):
        p = expit(self.etas[response](x1, x2) + self.alpha + rng.normal(0.0, self.run_sd))
        k = self.T / self.phi - 1.0
        return rng.beta(p * k, (1.0 - p) * k)

    def runs(self, coded, seed=1):
        rng = np.random.default_rng(seed)
        rows = []
        for r in coded.itertuples(index=False):
            ys = {resp: self.draw(resp, r.x1, r.x2, rng) for resp in self.etas}
            for v in range(N_VIDEOS):
                row = {"run_id": r.run_id, "video": self.videos[v], "T_frames": self.T[v]}
                row.update({resp: ys[resp][v] for resp in self.etas})
                rows.append(row)
        return pd.DataFrame(rows)


def _design():
    return rsm_design(FACTORS, kind="ccf", center_points=3, seed=0)


def _quad_world(seed=0):
    return _World({"mis_rate": _quad_mis, "miss_rate": _quad_miss}, seed=seed)


RESP = {
    "mis_rate": Response("mis_rate", target=0.0, upper=0.10),
    "miss_rate": Response("miss_rate", target=0.0, upper=0.30),
}


def _models(world, d, seed=1):
    df = world.runs(d.coded, seed=seed)
    return {r: fit_surface(df, d.coded, r, FACTORS) for r in world.etas}


# --- 만족도 · 종합 · 파레토 -----------------------------------------------------------------


def test_desirability_bounds():
    assert desirability(0.0, 0.0, 0.05) == 1.0
    assert desirability(0.05, 0.0, 0.05) == 0.0
    assert desirability(0.025, 0.0, 0.05) == pytest.approx(0.5)
    assert desirability(-0.01, 0.0, 0.05) == 1.0
    assert desirability(0.30, 0.0, 0.05) == 0.0


def test_composite_zero_if_any_zero():
    assert composite({"a": 0.0, "b": 0.9}, {"a": 1.0, "b": 1.0}) == 0.0
    assert composite({"a": 0.25, "b": 1.0}, {"a": 1.0, "b": 1.0}) == pytest.approx(0.5)
    # 가중 기하평균: (0.25^3 · 1^1)^(1/4)
    assert composite({"a": 0.25, "b": 1.0}, {"a": 3.0, "b": 1.0}) == pytest.approx(0.25 ** 0.75)


def test_pareto_front():
    pts = pd.DataFrame(
        {
            "mis_rate": [0.01, 0.02, 0.03, 0.02, 0.05, 0.01],
            "miss_rate": [0.30, 0.20, 0.10, 0.25, 0.10, 0.30],
            "tag": ["a", "b", "c", "dominated_by_b", "dominated_by_c", "dup_a"],
        }
    )
    front = pareto_front(pts)
    assert list(front["tag"]) == ["a", "b", "c"]
    assert front["mis_rate"].is_monotonic_increasing


# --- 적합 · 예측구간 · 진단 ----------------------------------------------------------------


def test_fit_recovers_quadratic_optimum():
    d = _design()
    models = _models(_quad_world(), d)
    rec = recommend(models, FACTORS, RESP).set_index("candidate")
    assert rec.loc["max_D", "x1_coded"] == pytest.approx(0.3, abs=0.1)
    assert rec.loc["max_D", "x2_coded"] == pytest.approx(-0.2, abs=0.1)
    assert rec.loc["max_D", "D"] > 0


def test_pi_contains_truth():
    d = _design()
    world = _quad_world()
    m = _models(world, d)["mis_rate"]
    xs = [(0.0, 0.0), (0.3, -0.2), (1.0, 1.0), (-1.0, -1.0), (-1.0, 1.0), (0.5, 0.5)]
    grid = pd.DataFrame(xs, columns=FACTORS)
    pred = m.predict(grid)
    assert list(pred.columns) == ["mean", "pi_low", "pi_high"]
    truth = np.array([world.true_mean("mis_rate", a, b) for a, b in xs])
    assert (pred["pi_low"].to_numpy() <= truth).all()
    assert (truth <= pred["pi_high"].to_numpy()).all()
    assert (pred["pi_low"] < pred["mean"]).all() and (pred["mean"] < pred["pi_high"]).all()


def test_pi_coverage_of_new_run_mean():
    """새 실행(같은 영상)의 영상 평균이 95% 예측구간에 들어가는 비율 ≥ 0.85 (시드 고정)."""
    d = _design()
    xs = [(0.0, 0.0), (0.6, -0.4), (1.0, 1.0)]
    grid = pd.DataFrame(xs, columns=FACTORS)
    hits = {x: [] for x in xs}
    for rep in range(12):
        world = _World({"mis_rate": _quad_mis}, seed=100 + rep, phi=4.0)
        df = world.runs(d.coded, seed=200 + rep)
        pred = fit_surface(df, d.coded, "mis_rate", FACTORS).predict(grid)
        rng = np.random.default_rng(300 + rep)
        for i, (a, b) in enumerate(xs):
            new = np.array([world.draw("mis_rate", a, b, rng).mean() for _ in range(60)])
            inside = (pred["pi_low"].iloc[i] <= new) & (new <= pred["pi_high"].iloc[i])
            hits[(a, b)].extend(inside.tolist())
    for x, h in hits.items():
        assert np.mean(h) >= 0.85, (x, np.mean(h))


def test_pi_coverage_with_shared_run_deviation():
    """실행마다 영상 공통 로짓 편차(SD 0.15)가 있어도 새 실행 영상 평균 포함률 ≥ 0.85."""
    d = _design()
    xs = [(0.0, 0.0), (0.6, -0.4), (1.0, 1.0)]
    grid = pd.DataFrame(xs, columns=FACTORS)
    hits = {x: [] for x in xs}
    for rep in range(12):
        world = _World({"mis_rate": _quad_mis}, seed=400 + rep, phi=1.5, run_sd=0.15)
        df = world.runs(d.coded, seed=500 + rep)
        pred = fit_surface(df, d.coded, "mis_rate", FACTORS).predict(grid)
        rng = np.random.default_rng(600 + rep)
        for i, (a, b) in enumerate(xs):
            new = np.array([world.draw("mis_rate", a, b, rng).mean() for _ in range(60)])
            inside = (pred["pi_low"].iloc[i] <= new) & (new <= pred["pi_high"].iloc[i])
            hits[(a, b)].extend(inside.tolist())
    for x, h in hits.items():
        assert np.mean(h) >= 0.85, (x, np.mean(h))


def test_lovo_ignores_video_heterogeneity():
    """완전한 2차 표면 + 큰 영상 효과(로짓 SD 1.0) → 영상 간 수준 차이를 부적합으로 보지 않는다."""
    d = _design()
    world = _World({"mis_rate": _quad_mis}, seed=2, video_sd=1.0)
    diag = _models(world, d)["mis_rate"].diagnostics
    assert diag["needs_space_filling"] is False, diag


def test_needs_space_filling_flag():
    d = _design()
    quad = _models(_quad_world(), d)["mis_rate"].diagnostics
    assert {"r2", "r2_adj", "r2_pred", "lovo_rmse", "needs_space_filling", "converged"} <= set(quad)
    assert quad["needs_space_filling"] is False
    wave_world = _World({"mis_rate": _wave}, seed=0)
    wave = _models(wave_world, d)["mis_rate"].diagnostics
    assert wave["needs_space_filling"] is True
    assert wave["r2_pred"] < 0.7


def test_mis_first_respects_upper():
    d = _design()
    world = _World(
        {
            "mis_rate": lambda a, b: -3.0 + 1.2 * a + 0.2 * b**2,
            "miss_rate": lambda a, b: -1.6 - 1.2 * a + 0.2 * b**2,
        },
        seed=0,
    )
    models = _models(world, d)
    resp = {
        "mis_rate": Response("mis_rate", target=0.0, upper=0.05),
        "miss_rate": Response("miss_rate", target=0.0, upper=0.20),
    }
    rec = recommend(models, FACTORS, resp, robust=True).set_index("candidate")
    assert list(rec.index) == ["max_D", "mis_first", "miss_first", "max_D_robust"]
    assert rec.loc["mis_first", "mis_rate_mean"] <= 0.05
    assert rec.loc["miss_first", "miss_rate_mean"] <= 0.20
    # mis 우선은 mis 상한에 닿을 때까지 x1 을 올려 miss 를 줄이고, miss 우선은 반대로 x1 을 내린다
    assert rec.loc["mis_first", "mis_rate_mean"] > 0.04
    assert rec.loc["mis_first", "x1_coded"] > rec.loc["miss_first", "x1_coded"]
    for col in ["mis_rate_pi_low", "mis_rate_pi_high", "miss_rate_pi_low", "D", "note", "grid_step"]:
        assert col in rec.columns


def test_all_zero_d_gives_nan_candidates():
    d = _design()
    models = _models(_quad_world(), d)
    resp = {
        "mis_rate": Response("mis_rate", target=0.0, upper=1e-4),
        "miss_rate": Response("miss_rate", target=0.0, upper=1e-4),
    }
    rec = recommend(models, FACTORS, resp, robust=True, grid_step=0.5).set_index("candidate")
    for cand in ["max_D", "max_D_robust"]:
        assert np.isnan(rec.loc[cand, "x1_coded"]) and np.isnan(rec.loc[cand, "mis_rate_mean"])
        assert "D = 0" in rec.loc[cand, "note"] or "= 0" in rec.loc[cand, "note"]
    assert (rec["grid_step"] == 0.5).all()


def test_grid_step_change_is_noted():
    d = rsm_design(["x1", "x2", "x3", "x4"], kind="ccf", center_points=3, seed=0)
    world4 = _World({"mis_rate": lambda a, b: -3.0 + 0.5 * a, "miss_rate": lambda a, b: -1.6 - 0.5 * a})
    rng = np.random.default_rng(0)
    rows = []
    for r in d.coded.itertuples(index=False):
        for v in range(N_VIDEOS):
            p = expit(world4.etas["mis_rate"](r.x1, r.x2) + world4.alpha[v] + 0.1 * r.x3)
            q = expit(world4.etas["miss_rate"](r.x1, r.x2) + world4.alpha[v] - 0.1 * r.x4)
            rows.append({"run_id": r.run_id, "video": f"v{v}", "T_frames": 500.0,
                         "mis_rate": rng.beta(p * 150, (1 - p) * 150),
                         "miss_rate": rng.beta(q * 150, (1 - q) * 150)})
    df = pd.DataFrame(rows)
    f4 = ["x1", "x2", "x3", "x4"]
    models = {r: fit_surface(df, d.coded, r, f4) for r in ["mis_rate", "miss_rate"]}
    resp = {"mis_rate": Response("mis_rate", upper=0.10), "miss_rate": Response("miss_rate", upper=0.30)}
    rec = recommend(models, f4, resp, grid_step=0.05)
    assert (rec["grid_step"] == pytest.approx(0.1)).all()
    assert rec["note"].str.contains("0.05").all()


def test_zero_responses_and_infeasible_constraint_do_not_crash():
    """mis_rate 가 대부분 0 (영상 둘은 전부 0) → 연속성 보정으로 적합, 불가능한 제약 → NaN + note."""
    d = _design()
    world = _quad_world()
    df = world.runs(d.coded, seed=1)
    df["mis_rate"] = np.where(df["video"].isin(["v0", "v1"]), 0.0, np.round(df["mis_rate"] * 10) / 10)
    m = fit_surface(df, d.coded, "mis_rate", FACTORS)
    diag = m.diagnostics
    assert diag["adjusted"] is True
    assert diag["refit_adjusted"] == 0  # 본 적합이 보정이면 재적합도 전부 보정 (따로 세지 않음)
    assert isinstance(diag["converged"], bool)
    pred = m.predict(pd.DataFrame([(0.0, 0.0)], columns=FACTORS))
    assert np.isfinite(pred.to_numpy()).all()
    models = {"mis_rate": m, "miss_rate": fit_surface(df, d.coded, "miss_rate", FACTORS)}
    resp = {
        "mis_rate": Response("mis_rate", target=0.0, upper=1e-9),
        "miss_rate": Response("miss_rate", target=0.0, upper=0.30),
    }
    rec = recommend(models, FACTORS, resp).set_index("candidate")
    assert np.isnan(rec.loc["mis_first", "x1_coded"])
    assert rec.loc["mis_first", "note"]
