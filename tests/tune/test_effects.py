"""lumipet_tune.effects 테스트: 영상별 주효과 · 영상 간 검정 · 이질성 · 판정."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from lumipet_tune.design import screening_design
from lumipet_tune.effects import (
    center_curvature,
    half_normal_points,
    lenth,
    per_video_effects,
    run_summary,
    summarize_all,
    summarize_effects,
)

FACTORS = list("ABCDEFG")
N_VIDEOS = 8
SE_R = 0.01


def _design():
    return screening_design(FACTORS, kind="res4", center_points=3, seed=0)


def _runs(
    coded,
    *,
    seed=0,
    block_sd=0.02,
    noise_sd=0.002,
    d_effects=None,
    a=0.05,
    b=-0.03,
    se=SE_R,
    center_value=None,
):
    """합성 runs.csv: y = 0.10 + a·A + b·B + (d_v/2)·D + 영상 블록 + 잡음.

    d_effects: 영상별 D 효과(high − low). center_value 를 주면 중심점 반응을 그 값으로 고정한다.
    """
    rng = np.random.default_rng(seed)
    blocks = rng.normal(0.0, block_sd, N_VIDEOS)
    noise = rng.normal(0.0, noise_sd, (len(coded), N_VIDEOS))
    rows = []
    for i, r in enumerate(coded.itertuples(index=False)):
        for v in range(N_VIDEOS):
            d = 0.0 if d_effects is None else d_effects[v] / 2
            y = 0.10 + a * r.A + b * r.B + d * r.D + blocks[v] + noise[i, v]
            if center_value is not None and r.CenterPt == 0:
                y = center_value
            rows.append(
                {
                    "run_id": r.run_id,
                    "video": f"v{v}",
                    "mis_rate": y,
                    "se_mis": se,
                    "miss_rate": 0.2 - y,
                    "se_miss": se,
                    "T_frames": 100 + 10 * v,
                }
            )
    return pd.DataFrame(rows)


def _table(df, coded, terms=FACTORS):
    return summarize_effects(per_video_effects(df, coded, "mis_rate", terms)).set_index("term")


# ---------------------------------------------------------------- 영상별 효과


def test_per_video_columns_and_factorial_only():
    d = _design()
    df = _runs(d.coded, center_value=5.0)  # 중심점이 쓰이면 효과가 크게 틀어진다
    pv = per_video_effects(df, d.coded, "mis_rate", ["A", "B"])
    assert {"term", "video", "effect", "se_within"} <= set(pv.columns)
    assert len(pv) == 2 * N_VIDEOS
    a = pv[pv.term == "A"].effect
    assert a.to_numpy() == pytest.approx(0.10, abs=0.005)


def test_se_within_formula():
    d = _design()
    df = _runs(d.coded)
    pv = per_video_effects(df, d.coded, "mis_rate", ["A"])
    n = int((d.coded.CenterPt == 1).sum())
    # c_r = ±2/N, se_within = sqrt(Σ c_r² se_r²) = 2·se/√N
    assert pv.se_within.to_numpy() == pytest.approx(2 * SE_R / np.sqrt(n))


def test_se_missing_for_other_response_is_nan():
    d = _design()
    df = _runs(d.coded)
    df["correct_rate"] = 1 - df["mis_rate"]
    pv = per_video_effects(df, d.coded, "correct_rate", ["A"])
    assert pv.se_within.isna().all()


def test_interaction_term_is_product_of_coded_columns():
    d = _design()
    df = _runs(d.coded)
    pv = per_video_effects(df, d.coded, "mis_rate", ["A:B"])
    fac = d.coded[d.coded.CenterPt == 1]
    x = (fac.A * fac.B).to_numpy()
    sub = df[df.video == "v0"].set_index("run_id").loc[fac.run_id, "mis_rate"].to_numpy()
    expect = sub[x > 0].mean() - sub[x < 0].mean()
    assert pv[pv.video == "v0"].effect.iloc[0] == pytest.approx(expect)


def test_factor_column_in_runs_does_not_shadow_coded():
    d = _design()
    df = _runs(d.coded)
    df["A"] = 123.0  # runs.csv 의 실제 설정값 열이 같은 이름이어도 코드값을 쓴다
    pv = per_video_effects(df, d.coded, "mis_rate", ["A"])
    assert pv.effect.to_numpy() == pytest.approx(0.10, abs=0.005)


def test_unknown_term_raises():
    d = _design()
    with pytest.raises(KeyError):
        per_video_effects(_runs(d.coded), d.coded, "mis_rate", ["Z"])


def test_effect_matches_ols():
    sm = pytest.importorskip("statsmodels.api")
    d = _design()
    df = _runs(d.coded, seed=3)
    pv = per_video_effects(df, d.coded, "mis_rate", FACTORS)
    fac = d.coded[d.coded.CenterPt == 1]
    for v in ["v0", "v5"]:
        y = df[df.video == v].set_index("run_id").loc[fac.run_id, "mis_rate"].to_numpy()
        fit = sm.OLS(y, sm.add_constant(fac[FACTORS].to_numpy(dtype=float))).fit()
        got = pv[pv.video == v].set_index("term").loc[FACTORS, "effect"].to_numpy()
        assert got == pytest.approx(2 * fit.params[1:], abs=1e-12)


# ---------------------------------------------------------------- 요약 · 판정


def test_summary_columns():
    d = _design()
    t = summarize_effects(per_video_effects(_runs(d.coded), d.coded, "mis_rate", FACTORS))
    assert list(t.columns) == [
        "term", "effect", "ci_low", "ci_high", "std_effect", "contribution", "p", "p_holm",
        "sign_agree", "n_videos", "I2", "Q", "effect_sd", "lenth_active", "verdict",
    ]


def test_recovers_known_effects():
    d = _design()
    t = _table(_runs(d.coded), d.coded)
    assert t.loc["A", "effect"] == pytest.approx(0.10, abs=0.005)
    assert t.loc["B", "effect"] == pytest.approx(-0.06, abs=0.005)
    assert t.loc["A", "ci_low"] < 0.10 < t.loc["A", "ci_high"]
    assert t.loc["A", "sign_agree"] == N_VIDEOS
    assert t.loc["B", "sign_agree"] == N_VIDEOS
    assert (t.n_videos == N_VIDEOS).all()
    # 잡음이 작으므로 A, B 가 거의 전부를 설명한다 (SS_A : SS_B = 0.1² : 0.06²)
    assert t.loc["A", "contribution"] == pytest.approx(100 * 0.01 / 0.0136, abs=1.0)
    assert t.contribution.sum() <= 100 + 1e-9


def test_t_test_and_ci_by_hand():
    d = _design()
    pv = per_video_effects(_runs(d.coded), d.coded, "mis_rate", FACTORS)
    t = summarize_effects(pv).set_index("term")
    e = pv[pv.term == "C"].effect.to_numpy()
    se = e.std(ddof=1) / np.sqrt(len(e))
    tstat = e.mean() / se
    assert t.loc["C", "std_effect"] == pytest.approx(tstat)
    assert t.loc["C", "p"] == pytest.approx(2 * stats.t.sf(abs(tstat), len(e) - 1))
    half = stats.t.ppf(0.975, len(e) - 1) * se
    assert t.loc["C", "ci_low"] == pytest.approx(e.mean() - half)
    assert t.loc["C", "ci_high"] == pytest.approx(e.mean() + half)
    assert t.loc["C", "effect_sd"] == pytest.approx(e.std(ddof=1))


def test_cochran_q_by_hand():
    d = _design()
    df = _runs(d.coded)
    rng = np.random.default_rng(9)
    df["se_mis"] = rng.uniform(0.005, 0.02, len(df))
    pv = per_video_effects(df, d.coded, "mis_rate", FACTORS)
    t = summarize_effects(pv).set_index("term")
    sub = pv[pv.term == "A"]
    w = 1 / sub.se_within.to_numpy() ** 2
    e = sub.effect.to_numpy()
    q = np.sum(w * (e - np.sum(w * e) / np.sum(w)) ** 2)
    assert t.loc["A", "Q"] == pytest.approx(q)
    assert t.loc["A", "I2"] == pytest.approx(max(0.0, (q - (len(e) - 1)) / q))


def test_verdicts():
    d = _design()
    t = _table(_runs(d.coded), d.coded)
    assert t.loc["A", "verdict"] == "active"
    assert t.loc["B", "verdict"] == "active"
    assert t.loc["C", "verdict"] == "undetermined"
    assert set(t.verdict) <= {"active", "undetermined", "video_dependent"}


def test_video_dependent():
    d = _design()
    half = [0.08] * 4 + [-0.08] * 4
    t = _table(_runs(d.coded, d_effects=half), d.coded)
    assert t.loc["D", "effect"] == pytest.approx(0.0, abs=0.005)
    assert t.loc["D", "verdict"] == "undetermined"  # 평균 ≈ 0 → 비유의, 영상 의존 아님

    mostly = [0.1] * 6 + [-0.02] * 2
    t = _table(_runs(d.coded, d_effects=mostly), d.coded)
    assert t.loc["D", "verdict"] == "video_dependent"
    assert t.loc["D", "I2"] >= 0.5
    assert t.loc["A", "verdict"] == "active"  # 다른 인자는 그대로


def test_video_dependent_by_sign_agreement():
    d = _design()
    # 영상 내 SE 가 커서 I² 는 작지만 8편 중 5편만 같은 방향 → 영상 의존
    mostly = [0.1] * 5 + [-0.001] * 3
    t = _table(_runs(d.coded, d_effects=mostly, se=10.0), d.coded)
    assert t.loc["D", "I2"] < 0.5
    assert t.loc["D", "lenth_active"]
    assert t.loc["D", "sign_agree"] == 5
    assert t.loc["D", "verdict"] == "video_dependent"


def test_holm_monotone():
    d = _design()
    pvs = {
        "mis_rate": per_video_effects(_runs(d.coded, seed=1), d.coded, "mis_rate", FACTORS),
        "miss_rate": per_video_effects(_runs(d.coded, seed=1), d.coded, "miss_rate", FACTORS),
    }
    t = summarize_all(pvs)
    assert len(t) == 2 * len(FACTORS)
    assert set(t.response) == {"mis_rate", "miss_rate"}
    assert (t.p_holm >= t.p - 1e-15).all()
    assert (t.p_holm <= 1).all()
    # 보정 p 의 순서가 원래 p 순서를 따른다
    s = t.sort_values("p")
    assert s.p_holm.is_monotonic_increasing


def test_holm_by_hand_across_responses():
    d = _design()
    pvs = {
        "mis_rate": per_video_effects(_runs(d.coded, seed=2), d.coded, "mis_rate", FACTORS),
        "miss_rate": per_video_effects(_runs(d.coded, seed=4), d.coded, "miss_rate", FACTORS),
    }
    t = summarize_all(pvs)
    p = t.p.to_numpy()
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    assert t.p_holm.to_numpy() == pytest.approx(adj)


def test_block_effect_removed():
    d = _design()
    big = _runs(d.coded, a=0.0, b=0.0, block_sd=0.3, seed=5)
    none = _runs(d.coded, a=0.0, b=0.0, block_sd=0.0, seed=5)
    tb = _table(big, d.coded)
    tn = _table(none, d.coded)
    assert (tb.verdict == "undetermined").all()
    # 블록 크기와 무관하게 기여율이 같다 → 분모에 블록 제곱합이 없다
    assert tb.contribution.to_numpy() == pytest.approx(tn.contribution.to_numpy())
    assert tb.contribution.sum() <= 100 + 1e-9
    assert tb.effect.to_numpy() == pytest.approx(tn.effect.to_numpy())


def test_center_points_not_used_as_error():
    d = _design()
    df = _runs(d.coded, center_value=0.1)  # 중심점 3 개가 완전히 같다
    t = _table(df, d.coded)
    assert (t.ci_high - t.ci_low > 0).all()
    # 중심점 행을 빼도 결과가 같다
    fac_ids = set(d.coded[d.coded.CenterPt == 1].run_id)
    t2 = _table(df[df.run_id.isin(fac_ids)], d.coded)
    pd.testing.assert_frame_equal(t, t2)
    cc = center_curvature(df, d.coded, "mis_rate")
    assert cc["center_range"] == 0.0
    assert cc["n_center"] == 3


def test_single_video_uses_lenth_only():
    d = _design()
    df = _runs(d.coded)
    t = _table(df[df.video == "v0"], d.coded)
    assert t.p.isna().all() and t.ci_low.isna().all() and t.std_effect.isna().all()
    assert t.Q.isna().all() and t.I2.isna().all()
    assert t.loc["A", "verdict"] == "active"  # Lenth 로 판정
    assert t.loc["C", "verdict"] == "undetermined"


def test_zero_se_gives_nan_i2_but_effect_sd():
    d = _design()
    t = _table(_runs(d.coded, se=0.0), d.coded)
    assert t.I2.isna().all() and t.Q.isna().all()
    assert t.effect_sd.notna().all()
    assert t.loc["A", "verdict"] == "active"  # NaN I² 는 영상 의존을 만들지 않는다


# ---------------------------------------------------------------- Lenth · 반정규


def test_lenth_by_hand():
    e = np.array([1.0, -2.0, 3.0, 4.0, 100.0])
    pse, me, active = lenth(e)
    # s0 = 1.5·3 = 4.5 → |e| < 11.25 : {1,2,3,4} → 중앙값 2.5 → PSE 3.75
    assert pse == pytest.approx(3.75)
    assert me == pytest.approx(stats.t.ppf(0.975, 5 / 3) * 3.75)
    assert active.tolist() == [False, False, False, False, True]


def test_lenth_needs_three_effects():
    _, _, active = lenth(np.array([1.0, 50.0]))
    assert not active.any()


def test_half_normal_points():
    s = pd.Series({"A": 0.1, "B": -0.3, "C": 0.02})
    h = half_normal_points(s)
    assert h.term.tolist() == ["C", "A", "B"]
    assert h.abs_effect.tolist() == pytest.approx([0.02, 0.1, 0.3])
    q = stats.norm.ppf(0.5 + 0.5 * (np.arange(1, 4) - 0.5) / 3)
    assert h.z.to_numpy() == pytest.approx(q)


# ---------------------------------------------------------------- 곡률 · 실행 요약


def test_center_curvature():
    d = _design()
    df = _runs(d.coded, center_value=0.3)
    cc = center_curvature(df, d.coded, "mis_rate")
    fac_ids = set(d.coded[d.coded.CenterPt == 1].run_id)
    fm = df[df.run_id.isin(fac_ids)].groupby("run_id").mis_rate.mean().mean()
    assert cc["factorial_mean"] == pytest.approx(fm)
    assert cc["center_mean"] == pytest.approx(0.3)
    assert cc["curvature"] == pytest.approx(fm - 0.3)


def test_run_summary_simple_and_weighted():
    df = pd.DataFrame(
        {
            "run_id": ["001", "001"],
            "video": ["a", "b"],
            "T_frames": [10, 90],
            "mis_rate": [0.5, 0.0],
            "miss_rate": [0.1, 0.3],
        }
    )
    s = run_summary(df).set_index("run_id")
    assert s.loc["001", "mis_rate"] == pytest.approx(0.25)
    assert s.loc["001", "mis_rate_tw"] == pytest.approx(0.05)
    assert s.loc["001", "miss_rate"] == pytest.approx(0.2)
    assert s.loc["001", "miss_rate_tw"] == pytest.approx(0.28)
    assert s.loc["001", "n_videos"] == 2
