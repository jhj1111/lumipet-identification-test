"""lumipet_tune.interactions 테스트: 2요인 상호작용 · 사슬 효과 · 인자×영상 행렬 · 다음 단계 후보."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lumipet_tune.design import alias_chains, full_factorial, screening_design
from lumipet_tune.effects import per_video_effects, summarize_all
from lumipet_tune.interactions import (
    chain_effects,
    chain_effects_all,
    factor_video_matrix,
    interaction_terms,
    next_stage_candidates,
)

N_VIDEOS = 8


def _runs(coded, fn, *, seed=0, block_sd=0.02, noise_sd=0.002):
    """합성 runs.csv: y = 0.10 + fn(행) + 영상 블록 + 잡음. miss_rate 는 같은 반응의 반전."""
    rng = np.random.default_rng(seed)
    blocks = rng.normal(0.0, block_sd, N_VIDEOS)
    noise = rng.normal(0.0, noise_sd, (len(coded), N_VIDEOS))
    rows = []
    for i, r in enumerate(coded.itertuples(index=False)):
        for v in range(N_VIDEOS):
            y = 0.10 + fn(r) + blocks[v] + noise[i, v]
            rows.append(
                {"run_id": r.run_id, "video": f"v{v}", "mis_rate": y, "se_mis": 0.01,
                 "miss_rate": 0.3 - y, "se_miss": 0.01, "T_frames": 100}
            )
    return pd.DataFrame(rows)


def _mains(df, design, response="mis_rate"):
    return per_video_effects(df, design.coded, response, design.factors)


def test_interaction_terms_all_pairs():
    assert interaction_terms(["A", "B", "C"]) == ["A:B", "A:C", "B:C"]
    assert interaction_terms(["A"]) == []


def test_full_factorial_interaction_recovered():
    d = full_factorial(list("ABC"), center_points=3, seed=0)
    df = _runs(d.coded, lambda r: 0.04 * r.A * r.B)
    terms = d.factors + interaction_terms(d.factors)
    s = summarize_all({"mis_rate": per_video_effects(df, d.coded, "mis_rate", terms)}).set_index("term")
    assert s.loc["A:B", "verdict"] == "active"
    assert s.loc["A:C", "verdict"] == "undetermined"
    assert s.loc["A:B", "effect"] == pytest.approx(0.08, abs=0.01)


def _res4():
    d = screening_design(list("ABCDEFG"), kind="res4", center_points=3, seed=0)
    chains = alias_chains(d)
    chain = next(c for c in chains if "C:D" in c)
    return d, chains, chain


def test_alias_chain_promotes_weak_parents():
    d, chains, chain = _res4()
    df = _runs(d.coded, lambda r: 0.05 * r.C * r.D)
    main = summarize_all({"mis_rate": _mains(df, d)})
    assert set(main["verdict"]) == {"undetermined"}  # 주효과는 0
    ch = chain_effects(df, d.coded, "mis_rate", chains)
    row = ch[ch["members"].str.split(";").apply(lambda m: "C:D" in m)].iloc[0]
    assert row["term"] == min(m for m in chain)
    assert row["verdict"] == "active"
    cands = {c["factor"]: c["reason"] for c in next_stage_candidates(main, ch, max_factors=20)}
    assert cands["C"] == "strong_alias_chain" and cands["D"] == "strong_alias_chain"


def test_chain_effects_columns_members_and_confounded():
    d, chains, chain = _res4()
    df = _runs(d.coded, lambda r: 0.05 * r.C * r.D)
    ch = chain_effects(df, d.coded, "mis_rate", chains)
    assert {"term", "members", "verdict", "effect", "std_effect", "p_holm"} <= set(ch.columns)
    assert len(ch) == len(chains)
    # Res III: 주효과를 포함한 사슬은 verdict NaN + 이유
    d3 = screening_design(list("ABCDEFG"), kind="res3", center_points=3, seed=0)
    c3 = alias_chains(d3)
    df3 = _runs(d3.coded, lambda r: 0.05 * r.A)
    out = chain_effects(df3, d3.coded, "mis_rate", c3)
    conf = out[out["reason"] == "confounded_with_main"]
    assert len(conf) > 0 and conf["verdict"].isna().all()
    assert out["verdict"].dropna().isin({"active", "undetermined", "video_dependent"}).all()


def test_chain_effects_all_holm_across_responses():
    d, chains, _ = _res4()
    df = _runs(d.coded, lambda r: 0.05 * r.C * r.D)
    allr = chain_effects_all(df, d.coded, ["mis_rate", "miss_rate"], chains)
    assert set(allr["response"]) == {"mis_rate", "miss_rate"}
    assert len(allr) == 2 * len(chains)
    single = chain_effects(df, d.coded, "mis_rate", chains).set_index("term")["p_holm"]
    both = allr[allr["response"] == "mis_rate"].set_index("term")["p_holm"]
    assert (both >= single - 1e-12).all()  # 가족이 커지면 p_holm 은 줄지 않는다
    assert (both > single + 1e-12).any()


def _main(rows):
    return pd.DataFrame(
        [{"response": r, "term": t, "verdict": v, "std_effect": s} for r, t, v, s in rows]
    )


def _chains(rows):
    return pd.DataFrame(
        [{"response": r, "term": m.split(";")[0], "members": m, "verdict": v, "std_effect": s}
         for r, m, v, s in rows]
    )


def test_candidates_ordered_and_capped():
    main = _main([
        ("mis_rate", "A", "active", 5.0), ("miss_rate", "A", "active", 9.0),
        ("mis_rate", "B", "active", -7.0),
        ("mis_rate", "C", "video_dependent", 4.0),
        ("mis_rate", "D", "undetermined", 1.0), ("mis_rate", "E", "undetermined", 0.5),
        ("mis_rate", "F", "undetermined", np.nan),
        ("mis_rate", "A:B", "active", 50.0),  # 상호작용 항은 인자 후보가 아니다
    ])
    chains = _chains([
        ("mis_rate", "D:E;F:G", "active", 6.0),
        ("mis_rate", "A:C;B:E", "undetermined", 0.1),
    ])
    out = next_stage_candidates(main, chains, max_factors=10)
    assert [(c["factor"], c["reason"]) for c in out] == [
        ("A", "active_main"), ("B", "active_main"), ("C", "video_dependent"),
        ("D", "strong_alias_chain"), ("E", "strong_alias_chain"),
        ("F", "strong_alias_chain"), ("G", "strong_alias_chain"),
    ]
    names = [c["factor"] for c in out]
    capped = next_stage_candidates(main, chains, max_factors=4)
    assert len(capped) == 4 and [c["factor"] for c in capped] == names[:4]


def test_candidate_keeps_better_reason_and_nan_last():
    main = _main([
        ("mis_rate", "A", "active", 3.0),
        ("mis_rate", "B", "active", np.nan),
        ("mis_rate", "C", "active", -2.0),
    ])
    chains = _chains([("mis_rate", "A:B", "video_dependent", 5.0)])
    out = next_stage_candidates(main, chains)
    assert [(c["factor"], c["reason"]) for c in out] == [
        ("A", "active_main"), ("C", "active_main"), ("B", "active_main"),
    ]


def test_factor_video_matrix_shape():
    d, _, _ = _res4()
    df = _runs(d.coded, lambda r: 0.05 * r.A)
    pv = _mains(df, d)
    m = factor_video_matrix(pv)
    assert m.shape == (7, N_VIDEOS)
    assert list(m.index) == d.factors
    assert list(m.columns) == [f"v{i}" for i in range(N_VIDEOS)]
    assert m.loc["A"].mean() == pytest.approx(0.10, abs=0.01)
