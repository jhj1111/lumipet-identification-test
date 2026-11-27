"""lumipet_tune.design 테스트: 선별 · 요인 · 반응표면 설계와 별칭."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from lumipet_tune.design import (
    Design,
    alias_chains,
    foldover,
    full_factorial,
    lhs_design,
    oat_design,
    rsm_design,
    screening_design,
)


def _names(k):
    return [f"f{i}" for i in range(k)]


def _fac(d: Design) -> np.ndarray:
    rows = d.coded[d.coded["CenterPt"] == 1]
    return rows[d.factors].to_numpy(dtype=float)


@pytest.mark.parametrize("k", [7, 12, 16])
def test_res4_main_effects_clear_of_2fi(k):
    d = screening_design(_names(k), kind="res4")
    x = _fac(d)
    for i in range(k):
        for a, b in itertools.combinations(range(k), 2):
            assert x[:, i] @ (x[:, a] * x[:, b]) == 0


def test_res4_32_runs_for_16_factors():
    d = screening_design(_names(16), kind="res4", center_points=3)
    assert (d.coded["CenterPt"] == 1).sum() == 32
    assert len(d.coded) == 35


def test_res4_16_runs_for_8_factors_and_limit():
    d = screening_design(_names(8), kind="res4")
    assert (d.coded["CenterPt"] == 1).sum() == 16
    with pytest.raises(ValueError, match="Res IV 32회는 16인자까지"):
        screening_design(_names(17), kind="res4")


@pytest.mark.parametrize("k", [7, 12, 16])
def test_res4_columns_orthogonal_balanced(k):
    x = _fac(screening_design(_names(k), kind="res4"))
    assert np.all(np.isin(x, [-1, 1]))
    assert np.all(x.sum(axis=0) == 0)
    gram = x.T @ x
    assert np.array_equal(gram, np.eye(k) * len(x))


def test_res4_small_k_is_full_factorial():
    d = screening_design(_names(3), kind="res4")
    assert (d.coded["CenterPt"] == 1).sum() == 8


def test_full_factorial_small_k():
    d = screening_design(_names(4))  # auto
    assert d.kind == "full"
    assert len(d.coded) == 16 + 3
    assert (d.coded["CenterPt"] == 0).sum() == 3
    assert d.coded[d.factors][d.coded["CenterPt"] == 0].eq(0).all().all()


def test_auto_large_k_is_res4():
    assert screening_design(_names(6)).kind == "res4"


def test_center_points_last_in_stdorder():
    d = full_factorial(_names(3), center_points=2, seed=0)
    c = d.coded
    assert list(c["StdOrder"]) == list(range(1, 11))
    assert list(c["CenterPt"]) == [1] * 8 + [0] * 2
    assert sorted(c["RunOrder"]) == list(range(1, 11))


def test_res3_and_pb_sizes():
    assert (screening_design(_names(7), kind="res3").coded["CenterPt"] == 1).sum() == 8
    assert (screening_design(_names(10), kind="pb").coded["CenterPt"] == 1).sum() == 12


def test_res5_runs():
    d = screening_design(_names(6), kind="res5")
    assert (d.coded["CenterPt"] == 1).sum() == 32


def test_ccf_rows():
    d = rsm_design(_names(3), kind="ccf", center_points=3)
    c = d.coded
    assert len(c) == 17
    assert (c["CenterPt"] == 1).sum() == 8
    assert (c["CenterPt"] == -1).sum() == 6
    assert (c["CenterPt"] == 0).sum() == 3
    ax = c[c["CenterPt"] == -1][d.factors].to_numpy()
    assert set(np.unique(ax)) == {-1.0, 0.0, 1.0}
    assert ((ax != 0).sum(axis=1) == 1).all()


def test_bbd_rows():
    d = rsm_design(_names(3), kind="bbd", center_points=3)
    assert len(d.coded) == 12 + 3
    assert (d.coded["CenterPt"] == 0).sum() == 3


def test_randomization_reproducible():
    a = screening_design(_names(7), kind="res4", seed=1)
    b = screening_design(_names(7), kind="res4", seed=1)
    c = screening_design(_names(7), kind="res4", seed=2)
    assert list(a.coded["RunOrder"]) == list(b.coded["RunOrder"])
    assert list(a.coded["RunOrder"]) != list(c.coded["RunOrder"])
    assert list(a.coded["StdOrder"]) == list(c.coded["StdOrder"])


def test_alias_chains_res3_has_main_2fi():
    d = screening_design(_names(7), kind="res3")
    chains = alias_chains(d)
    assert any(
        any(":" not in t for t in ch) and any(":" in t for t in ch) for ch in chains
    )
    assert all(len(ch) >= 2 for ch in chains)


def test_alias_chains_res4_no_main_with_2fi():
    chains = alias_chains(screening_design(_names(7), kind="res4"))
    for ch in chains:
        mains = [t for t in ch if ":" not in t]
        assert not (mains and len(mains) < len(ch))


def test_alias_chains_full_is_empty():
    assert alias_chains(full_factorial(_names(4))) == []


def test_oat_rows():
    d = oat_design(_names(5))
    assert len(d.coded) == 11
    x = d.coded[d.factors].to_numpy()
    assert ((x != 0).sum(axis=1) <= 1).all()
    assert (d.coded["CenterPt"] == 0).sum() == 1
    assert d.coded["CenterPt"].iloc[-1] == 0


def test_lhs_design():
    d = lhs_design(_names(4), n=20, seed=3)
    x = d.coded[d.factors].to_numpy()
    assert x.shape == (20, 4)
    assert x.min() >= -1 and x.max() <= 1
    assert len(np.unique(x[:, 0])) == 20


def test_with_stage_run_id():
    d = full_factorial(_names(2), center_points=1)
    assert list(d.coded["run_id"]) == ["001", "002", "003", "004", "005"]
    s = d.with_stage("s1")
    assert s.coded["run_id"].iloc[0] == "s1-001"
    assert d.coded["run_id"].iloc[0] == "001"  # 원본 불변


def test_foldover():
    d = screening_design(_names(5), kind="res3", center_points=2)
    fo = foldover(d, seed=0)
    n = int((d.coded["CenterPt"] == 1).sum())
    assert len(fo.coded) == n
    assert fo.center_points == 0
    assert list(fo.coded["StdOrder"]) == list(range(len(d.coded) + 1, len(d.coded) + n + 1))
    assert np.array_equal(fo.coded[fo.factors].to_numpy(), -_fac(d))
