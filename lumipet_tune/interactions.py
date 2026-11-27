"""2요인 상호작용 · 인자×영상 행렬 · 다음 단계 후보 (스펙 §6.3).

효과 계층(주효과 > 2요인)은 판정이 아니라 정렬 보조일 뿐이다 (§6.1). 별칭 사슬 안의 항은
구분할 수 없으므로, 사슬마다 대표 항 하나만 모형에 넣고 ``members`` 열에 구성 항을 모두 적는다.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from lumipet_tune.effects import _SUMMARY_COLUMNS, per_video_effects, summarize_all, summarize_effects


_META = {"StdOrder", "RunOrder", "CenterPt", "run_id"}
CONFOUNDED = "confounded_with_main"

# 후보 등급: 작을수록 좋다
_GRADE = {"active_main": 0, "video_dependent": 1, "strong_alias_chain": 2}
_STRONG = {"active", "video_dependent"}


def interaction_terms(factors: list[str]) -> list[str]:
    """모든 쌍의 2요인 상호작용 항 ``"A:B"`` (인자 순서 유지)."""
    return [f"{a}:{b}" for a, b in itertools.combinations(factors, 2)]


def factor_video_matrix(pv: pd.DataFrame) -> pd.DataFrame:
    """행 term, 열 video, 값 effect (히트맵용). 행 · 열 순서는 처음 나타난 순서."""
    terms = list(dict.fromkeys(pv["term"]))
    videos = list(dict.fromkeys(pv["video"]))
    m = pv.pivot(index="term", columns="video", values="effect")
    return m.loc[terms, videos]


def _split_chains(coded: pd.DataFrame, chains: list[list[str]]):
    """(주효과 인자, 2요인만의 사슬 [(대표, 구성)], 주효과를 포함한 사슬 [(대표, 구성)])."""
    factors = [c for c in coded.columns if c not in _META]
    own, confounded = [], []
    for chain in chains:
        members = sorted(chain)
        (confounded if any(":" not in m for m in members) else own).append((members[0], members))
    return factors, own, confounded


def _chain_pv(df: pd.DataFrame, coded: pd.DataFrame, response: str, chains: list[list[str]]):
    """영상별 효과 중 사슬 대표 항만 남긴 표 + 사슬 메타 (대표 → 구성 · 이유).

    영상마다 주효과 전부 + 대표 항 전부를 한 모형에 넣는다. 2요인만의 사슬끼리는 서로 직교
    (사슬 = 별칭 동치류)이고 Res IV 에서는 주효과와도 직교라 추정이 서로 섞이지 않는다.
    """
    factors, own, confounded = _split_chains(coded, chains)
    reps = [r for r, _ in own]
    pv = per_video_effects(df, coded, response, factors + reps)
    pv = pv[pv["term"].isin(reps)]
    meta = {r: (";".join(m), None) for r, m in own}
    meta.update({r: (";".join(m), CONFOUNDED) for r, m in confounded})
    return pv, meta, [r for r, _ in confounded]


def _decorate(t: pd.DataFrame, meta: dict, confounded: list[str]) -> pd.DataFrame:
    """members · reason 열을 붙이고, 주효과와 섞인 사슬은 판정 NaN 행으로 덧붙인다."""
    rows = [{"term": r} for r in confounded]
    if rows:
        t = pd.concat([t, pd.DataFrame(rows)], ignore_index=True)
    t.insert(t.columns.get_loc("term") + 1, "members", t["term"].map(lambda r: meta[r][0]))
    t["reason"] = t["term"].map(lambda r: meta[r][1])
    return t


def chain_effects(
    df: pd.DataFrame, coded: pd.DataFrame, response: str, chains: list[list[str]]
) -> pd.DataFrame:
    """한 반응의 별칭 사슬별 대표 대비 효과 · 판정 (``summarize_effects`` 열 + ``members`` · ``reason``).

    대표 = 사슬 구성 항 중 사전순 첫째. 사슬 안의 항은 구분되지 않으므로 효과는 사슬 전체의
    합이며, 구성 항은 ``members`` (";" 로 연결) 에 적는다. 주효과를 포함한 사슬(Res III)은
    주효과가 다른 항과 섞였다는 뜻이라 모형에서 빼고 verdict NaN, reason ``confounded_with_main``
    으로 보고한다. Holm 은 이 반응의 사슬 항 가족 안에서만 한다.
    """
    pv, meta, confounded = _chain_pv(df, coded, response, chains)
    t = summarize_effects(pv) if len(pv) else pd.DataFrame(columns=_SUMMARY_COLUMNS)
    return _decorate(t, meta, confounded)


def chain_effects_all(
    df: pd.DataFrame, coded: pd.DataFrame, responses: list[str], chains: list[list[str]]
) -> pd.DataFrame:
    """여러 반응의 사슬 효과 긴 표 (``response`` 열). Holm 은 반응 × 사슬 항 전체에 한 번."""
    pvs, metas, confounded = {}, {}, []
    for resp in responses:
        pvs[resp], metas[resp], confounded = _chain_pv(df, coded, resp, chains)
    meta = next(iter(metas.values()), {})
    t = summarize_all({r: pv for r, pv in pvs.items() if len(pv)}) if any(len(p) for p in pvs.values()) \
        else pd.DataFrame(columns=["response", *_SUMMARY_COLUMNS])
    t = _decorate(t, meta, [])
    if confounded:
        extra = pd.DataFrame(
            [{"response": r, "term": c, "members": meta[c][0], "reason": CONFOUNDED}
             for r in responses for c in confounded]
        )
        t = pd.concat([t, extra], ignore_index=True)
    return t


def _abs(x) -> float:
    return abs(float(x)) if pd.notna(x) else -np.inf  # NaN 은 같은 등급에서 맨 뒤


def next_stage_candidates(main: pd.DataFrame, chains: pd.DataFrame, max_factors: int = 4) -> list[dict]:
    """다음 단계 후보 인자 ``[{"factor", "reason"}]`` (길이 ≤ max_factors, 정렬됨).

    ``main`` 은 ``summarize_all`` 출력 (반응 여러 개 가능). 인자의 등급은 반응 중 가장 좋은 것:
    active_main > video_dependent > strong_alias_chain. 같은 등급은 |std_effect| 큰 순 (NaN 은 뒤),
    그래도 같으면 입력 순서. 효과 계층은 정렬에만 쓰며 후보에서 빼는 근거가 아니다 — 주효과가
    undetermined 여도 강한 사슬(active · video_dependent)의 구성 인자는 후보가 된다.
    """
    best: dict[str, tuple[int, float]] = {}

    def offer(factor: str, grade: str, std) -> None:
        key = (_GRADE[grade], -_abs(std))
        if factor not in best or key < best[factor][:2]:
            best[factor] = (*key, grade)

    for r in main.itertuples(index=False):
        if ":" in str(r.term):
            continue
        if r.verdict == "active":
            offer(r.term, "active_main", r.std_effect)
        elif r.verdict == "video_dependent":
            offer(r.term, "video_dependent", r.std_effect)
    for r in chains.itertuples(index=False):
        if r.verdict not in _STRONG or pd.isna(r.members):
            continue
        for f in dict.fromkeys(n for m in str(r.members).split(";") for n in m.split(":")):
            offer(f, "strong_alias_chain", r.std_effect)

    order = {f: i for i, f in enumerate(best)}
    ranked = sorted(best, key=lambda f: (best[f][0], best[f][1], order[f]))
    return [{"factor": f, "reason": best[f][2]} for f in ranked[:max_factors]]
