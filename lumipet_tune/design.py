"""실험 설계 생성 · 무작위화 · 별칭 구조.

코드값(-1..+1)과 인자 이름만 다룬다. 실제 설정값 변환은 config.py 의 몫이다.
``coded`` 열: StdOrder, RunOrder, CenterPt, run_id + 인자.
CenterPt 는 Minitab 규약: 1=요인점, 0=중심점, -1=축점.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd
import pyDOE3

KINDS = ("auto", "full", "res3", "pb", "res4", "res5")
_META = ["StdOrder", "RunOrder", "CenterPt", "run_id"]


@dataclass
class Design:
    kind: str
    factors: list[str]
    coded: pd.DataFrame
    center_points: int

    def with_stage(self, stage: str) -> "Design":
        """run_id 를 ``{stage}-{StdOrder:03d}`` 로 바꾼 복사본."""
        coded = self.coded.copy()
        coded["run_id"] = [f"{stage}-{s:03d}" for s in coded["StdOrder"]]
        return replace(self, coded=coded)


def _assemble(
    kind: str,
    factors: list[str],
    points: np.ndarray,
    flags: np.ndarray,
    center_points: int,
    seed: int | None,
    std_start: int = 1,
) -> Design:
    """요인/축점 행 + 중심점 행을 표준 순서로 쌓고 RunOrder 를 부여한다."""
    k = len(factors)
    x = np.vstack([points, np.zeros((center_points, k))]).astype(float) + 0.0
    cp = np.concatenate([flags, np.zeros(center_points, dtype=int)])
    n = len(x)
    std = np.arange(std_start, std_start + n)
    run = np.arange(1, n + 1) if seed is None else np.random.default_rng(seed).permutation(n) + 1
    df = pd.DataFrame(x, columns=factors)
    df.insert(0, "run_id", [f"{s:03d}" for s in std])
    df.insert(0, "CenterPt", cp)
    df.insert(0, "RunOrder", run)
    df.insert(0, "StdOrder", std)
    return Design(kind=kind, factors=list(factors), coded=df, center_points=center_points)


def _check(factors: list[str]) -> None:
    if len(factors) < 1:
        raise ValueError("인자가 하나 이상 필요하다")
    if len(set(factors)) != len(factors):
        raise ValueError("인자 이름이 중복되었다")


def _saturated(k: int, m: int) -> np.ndarray:
    """2^m 행의 기본 열 m개와 그 모든 곱 열(2^m - 1개) 중 앞의 k개 (Res III)."""
    base = np.array(list(itertools.product([-1, 1], repeat=m)))
    cols = []
    for r in range(1, m + 1):
        for idx in itertools.combinations(range(m), r):
            cols.append(np.prod(base[:, idx], axis=1))
    if k > len(cols):
        raise ValueError(f"2^{m} 행 설계는 {len(cols)}인자까지")
    return np.stack(cols[:k], axis=1)


def _res3_points(k: int) -> np.ndarray:
    m = 3
    while 2**m - 1 < k:
        m += 1
    return _saturated(k, m)


def _res4_points(k: int) -> np.ndarray:
    """폴드오버 구성: Res III 반 크기 + 부호 반전 행, k 번째 열 = [+1..., -1...]."""
    if k > 16:
        raise ValueError("Res IV 32회는 16인자까지")
    m = 3 if k <= 8 else 4
    base = _saturated(k - 1, m)
    top = np.hstack([base, np.ones((len(base), 1), dtype=int)])
    bottom = np.hstack([-base, -np.ones((len(base), 1), dtype=int)])
    return np.vstack([top, bottom])


def full_factorial(factors: list[str], center_points: int = 3, seed: int = 0) -> Design:
    _check(factors)
    pts = pyDOE3.ff2n(len(factors))
    return _assemble("full", factors, pts, np.ones(len(pts), dtype=int), center_points, seed)


def screening_design(
    factors: list[str], kind: str = "auto", center_points: int = 3, seed: int = 0
) -> Design:
    """선별 설계. auto: k ≤ 5 → full, 그 외 → res4.

    kind="res4" 에서 k ≤ 4 이면 완전요인으로 대신한다 (Res IV 이상이므로 충분하다).
    res5 도 k ≤ 5 이면 완전요인이다.
    """
    _check(factors)
    if kind not in KINDS:
        raise ValueError(f"kind 는 {KINDS} 중 하나여야 한다: {kind}")
    k = len(factors)
    if kind == "auto":
        kind = "full" if k <= 5 else "res4"
    if kind == "full" or (kind == "res4" and k <= 4) or (kind == "res5" and k <= 5):
        d = full_factorial(factors, center_points, seed)
        d.kind = kind
        return d
    if kind == "res3":
        pts = _res3_points(k)
    elif kind == "pb":
        pts = pyDOE3.pbdesign(k)
    elif kind == "res4":
        pts = _res4_points(k)
    else:  # res5
        pts = pyDOE3.fracfact_by_res(k, 5)
    return _assemble(kind, factors, pts, np.ones(len(pts), dtype=int), center_points, seed)


def foldover(design: Design, seed: int = 0) -> Design:
    """요인점의 부호를 모두 뒤집은 새 실행만 반환한다 (중심점 추가 없음)."""
    rows = design.coded[design.coded["CenterPt"] == 1]
    pts = -rows[design.factors].to_numpy(dtype=float)
    start = int(design.coded["StdOrder"].max()) + 1
    return _assemble(
        f"{design.kind}-foldover", design.factors, pts,
        np.ones(len(pts), dtype=int), 0, seed, std_start=start,
    )


def rsm_design(
    factors: list[str],
    kind: Literal["ccf", "bbd"] = "ccf",
    center_points: int = 3,
    seed: int = 0,
) -> Design:
    """반응표면 설계. ccf 는 면중심 중심합성(축점 ±1), bbd 는 Box-Behnken."""
    _check(factors)
    k = len(factors)
    if kind == "ccf":
        pts = pyDOE3.ccdesign(k, center=(0, 0), face="ccf")
        flags = np.where((pts != 0).all(axis=1), 1, -1)
    elif kind == "bbd":
        if k < 3:
            raise ValueError("Box-Behnken 은 3인자 이상")
        pts = pyDOE3.bbdesign(k, center=0)
        flags = np.ones(len(pts), dtype=int)
    else:
        raise ValueError(f"kind 는 ccf | bbd: {kind}")
    return _assemble(kind, factors, pts, flags, center_points, seed)


def lhs_design(factors: list[str], n: int, seed: int = 0) -> Design:
    """라틴 초입방 표본(코드값 -1..+1 연속). 중심점 없음."""
    _check(factors)
    u = pyDOE3.lhs(len(factors), samples=n, seed=seed)
    return _assemble("lhs", factors, 2 * u - 1, np.ones(n, dtype=int), 0, seed)


def oat_design(factors: list[str]) -> Design:
    """한 번에 한 인자씩: 인자별 ±1 (2k 행) + 중심 1행. RunOrder 는 표준 순서."""
    _check(factors)
    k = len(factors)
    pts = np.zeros((2 * k, k))
    for i in range(k):
        pts[2 * i, i] = -1
        pts[2 * i + 1, i] = 1
    return _assemble("oat", factors, pts, np.ones(2 * k, dtype=int), 1, None)


def alias_chains(design: Design, max_order: int = 2) -> list[list[str]]:
    """요인점 행에서 열이 완전 상관(|r|=1)인 항 묶음. 항 이름은 "A", "A:B".

    중심점·축점은 제외한다. 2개 이상 항이 묶인 사슬만 돌려준다.
    """
    rows = design.coded[design.coded["CenterPt"] == 1]
    x = rows[design.factors].to_numpy(dtype=float)
    terms: list[tuple[str, np.ndarray]] = []
    for order in range(1, max_order + 1):
        for idx in itertools.combinations(range(len(design.factors)), order):
            col = np.prod(x[:, idx], axis=1)
            if np.ptp(col) == 0:  # 상수 열은 절편과 구별되지 않아 제외
                continue
            terms.append((":".join(design.factors[i] for i in idx), col))
    groups: dict[tuple, list[str]] = {}
    for name, col in terms:
        nz = col[np.flatnonzero(col)[0]]
        key = tuple(np.round(col * np.sign(nz), 9))
        groups.setdefault(key, []).append(name)
    return [g for g in groups.values() if len(g) >= 2]
