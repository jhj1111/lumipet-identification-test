"""주효과 · 영상 간 검정 · 이질성 · Lenth · 판정 (스펙 §6.1–6.2).

영상은 블록이자 반복 단위다 (§5.1). 인자마다 영상별 효과 e_v 를 먼저 내고, 그 평균을 영상 간 t 검정
(자유도 = 영상 수 − 1)으로 본다. 영상 간 변동이 오차항이므로 중심점 반복은 오차로 쓰지 않는다 (§5.2).

- 항 이름 ``"A:B"`` 는 코드값 열의 곱이다 (2요인 상호작용, Task 8 재사용).
- 판정 어휘는 ``active`` / ``undetermined`` / ``video_dependent`` 뿐이다 (§6.1).
- 판정: 영상 간 t 검정이 정의되면 ``p_holm < 0.05`` 만으로 ``active`` 를 정한다. Lenth 는 t 검정이
  불가능할 때(영상 1편 등)만 쓰고, 그때는 동시 한계 SME 로 가족 오류를 막는다. 개별 ME 기준
  ``lenth_active`` 는 반정규 · 파레토 그림의 기준선용으로만 보고한다.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)

ALPHA = 0.05
I2_LIMIT = 0.5
SIGN_LIMIT = 0.75

# 리포트 문장(Task 11)이 인용하는 I² 해석 주의
I2_NOTE = (
    "I² 는 하한값이다 — 같은 영상의 실행들은 같은 프레임을 채점하므로 영상 내 오차가 양의 상관을 가지며, "
    "독립 가정의 se_within 은 과대 추정된다."
)

_SUMMARY_COLUMNS = [
    "term", "effect", "ci_low", "ci_high", "std_effect", "contribution", "p", "p_holm",
    "sign_agree", "n_videos", "I2", "Q", "effect_sd", "lenth_active", "lenth_sme_active",
    "verdict",
]


def _se_column(response: str) -> str | None:
    """``<x>_rate`` 의 영상 내 SE 열 이름 (``se_<x>``). 그 외 반응은 없음."""
    return f"se_{response[: -len('_rate')]}" if response.endswith("_rate") else None


def _term_values(coded: pd.DataFrame, term: str) -> pd.Series:
    """항의 코드값: ``"A:B"`` → A·B. 없는 인자면 KeyError."""
    names = term.split(":")
    missing = [n for n in names if n not in coded.columns]
    if missing:
        raise KeyError(f"설계에 없는 인자: {missing} (항 {term!r})")
    return coded[names].astype(float).prod(axis=1)


def _check_unique(df: pd.DataFrame) -> None:
    """(run_id, video) 중복 행은 분석을 조용히 뒤섞으므로 오류."""
    dup = df.duplicated(["run_id", "video"], keep=False)
    if dup.any():
        pairs = df.loc[dup, ["run_id", "video"]].drop_duplicates().values.tolist()
        raise ValueError(f"(run_id, video) 가 중복된 행이 있다: {pairs[:5]}")


def _factorial(df: pd.DataFrame, coded: pd.DataFrame, response: str) -> pd.DataFrame:
    """요인점(CenterPt == 1) 행만 남기고 run_id 로 설계에 붙인다. 반응 결측 행은 버린다."""
    _check_unique(df)
    se_col = _se_column(response)
    part = df[["run_id", "video", response]].copy()
    part["_se"] = df[se_col].astype(float) if se_col and se_col in df.columns else np.nan
    fac = coded.loc[coded["CenterPt"] == 1, ["run_id"]]
    out = part.merge(fac, on="run_id", how="inner")
    return out[out[response].notna()]


def per_video_effects(
    df: pd.DataFrame, coded: pd.DataFrame, response: str, terms: list[str]
) -> pd.DataFrame:
    """영상별 효과 표: 열 ``term, video, effect, se_within, n_runs, ss_total``.

    영상마다 요인점 행에 OLS (절편 + ``terms``) 를 맞추고 effect = 2β (high − low) 로 둔다.
    대비 행렬 C = 2·(XᵀX)⁻¹Xᵀ, se_within = sqrt(Σ c_r² se_r²) (se_r 는 ``se_mis`` / ``se_miss``,
    그 외 반응은 NaN). 직교 · 균형 설계에서는 c_r = ±2/N, 곧 high 평균 − low 평균과 같고,
    실행이 빠진 영상에서도 다른 항이 섞이지 않는다. X 가 계수 부족(별칭 항을 함께 넣었거나 실행이
    너무 많이 빠짐)인 영상은 그 영상의 효과를 전부 NaN 으로 두고 경고 로그를 남긴다.

    ``n_runs`` · ``ss_total`` 은 기여율 계산용: 영상 평균을 뺀(블록 중심화) 반응을 실행별로 평균한
    값의 실행 수와 총제곱합. 중심점 · 축점 행은 쓰지 않는다. runs.csv 에 인자와 같은 이름의
    실제 설정값 열이 있어도 코드값은 ``coded`` 에서만 가져온다. (run_id, video) 중복은 ValueError.
    """
    values = {t: _term_values(coded, t) for t in terms}
    fac = _factorial(df, coded, response)
    x_all = pd.DataFrame({t: v.to_numpy() for t, v in values.items()}, index=coded["run_id"])

    # 기여율용: 영상(블록) 평균을 빼고 실행별로 평균 → 블록 효과가 분모에 들어가지 않는다
    centred = fac[response] - fac.groupby("video")[response].transform("mean")
    ybar = centred.groupby(fac["run_id"]).mean()
    ss_total = float(((ybar - ybar.mean()) ** 2).sum())
    n_runs = len(ybar)

    rows = []
    for video, sub in fac.groupby("video", sort=False):
        y = sub[response].to_numpy(dtype=float)
        se = sub["_se"].to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(sub)), x_all.loc[sub["run_id"], terms].to_numpy(dtype=float)])
        if np.linalg.matrix_rank(x) < x.shape[1]:
            log.warning("영상 %s: 설계 행렬이 계수 부족이라 효과를 추정할 수 없다 (%s)", video, terms)
            effects = np.full(len(terms), np.nan)
            ses = np.full(len(terms), np.nan)
        else:
            c = 2.0 * np.linalg.solve(x.T @ x, x.T)[1:]
            effects = c @ y
            ses = np.sqrt((c**2) @ (se**2))
        for t, e, s in zip(terms, effects, ses):
            rows.append(
                {
                    "term": t,
                    "video": video,
                    "effect": float(e),
                    "se_within": float(s),
                    "n_runs": n_runs,
                    "ss_total": ss_total,
                }
            )
    return pd.DataFrame(rows, columns=["term", "video", "effect", "se_within", "n_runs", "ss_total"])


def lenth(effects) -> dict:
    """Lenth PSE: s0 = 1.5·median|e|, PSE = 1.5·median(|e| : |e| < 2.5·s0).

    ME = t(0.975, m/3)·PSE (개별), SME = t(γ, m/3)·PSE, γ = (1 + 0.95^(1/m))/2 (동시).
    반환 ``{"pse", "me", "sme", "active", "sme_active"}`` (active = |e| > ME, sme_active = |e| > SME).
    효과가 3개 미만이거나 PSE = 0 이면 잡음을 추정할 수 없으므로 전부 False (NaN 효과도 False).
    """
    e = np.asarray(effects, dtype=float)
    ok = np.isfinite(e)
    a = np.abs(e[ok])
    m = len(a)
    none = np.zeros(len(e), dtype=bool)
    if m < 3:
        return {"pse": np.nan, "me": np.nan, "sme": np.nan, "active": none, "sme_active": none.copy()}
    s0 = 1.5 * np.median(a)
    small = a[a < 2.5 * s0]
    pse = 1.5 * float(np.median(small)) if len(small) else 0.0
    gamma = (1 + 0.95 ** (1 / m)) / 2
    me = float(stats.t.ppf(0.975, m / 3) * pse)
    sme = float(stats.t.ppf(gamma, m / 3) * pse)
    active, sme_active = none.copy(), none.copy()
    if pse > 0:
        active[ok] = a > me
        sme_active[ok] = a > sme
    return {"pse": pse, "me": me, "sme": sme, "active": active, "sme_active": sme_active}


def _holm(p: pd.Series) -> pd.Series:
    """Holm 보정. NaN p 는 가족에서 빼고 NaN 으로 둔다."""
    out = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna().sort_values(kind="mergesort")
    m = len(valid)
    running = 0.0
    for rank, (idx, pv) in enumerate(valid.items()):
        running = max(running, min(1.0, (m - rank) * pv))
        out[idx] = running
    return out


def _one_term(sub: pd.DataFrame) -> dict:
    """한 항의 영상 간 t 검정 · 이질성 · 기여율 (Holm · Lenth · 판정 제외)."""
    e = sub["effect"].to_numpy(dtype=float)
    se = sub["se_within"].to_numpy(dtype=float)
    n = int(np.isfinite(e).sum())
    e_ok = e[np.isfinite(e)]
    mean = float(e_ok.mean()) if n else np.nan
    sd = float(e_ok.std(ddof=1)) if n >= 2 else np.nan

    # 영상 간 t 검정 (df = n − 1). 영상 1편이거나 영상 간 변동이 0 이면 검정 불가 → NaN
    p = ci_low = ci_high = tstat = np.nan
    if n >= 2 and sd > 0:
        se_mean = sd / np.sqrt(n)
        tstat = mean / se_mean
        p = float(2 * stats.t.sf(abs(tstat), n - 1))
        half = float(stats.t.ppf(1 - ALPHA / 2, n - 1) * se_mean)
        ci_low, ci_high = mean - half, mean + half

    # Cochran Q · I² (역분산 가중): e · se 가 모두 유한한 영상만, df = 그 수 − 1.
    # 그중 se 가 0 인 영상이 있거나 2편 미만이면 정의되지 않음 → NaN. I² 는 하한값 (I2_NOTE).
    q = i2 = np.nan
    pair = np.isfinite(e) & np.isfinite(se)
    k = int(pair.sum())
    if k >= 2 and np.all(se[pair] > 0):
        ep, w = e[pair], 1.0 / se[pair] ** 2
        ew = np.sum(w * ep) / np.sum(w)
        q = float(np.sum(w * (ep - ew) ** 2))
        i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0

    sign = np.sign(mean) if np.isfinite(mean) else 0.0
    sign_agree = int(np.sum(np.sign(e_ok) == sign)) if sign != 0 else 0

    # 기여율: SS_term = N·effect²/4, 분모 = 블록 중심화 반응의 실행별 평균의 총제곱합.
    # 직교 · 균형 설계에서 정확하고, 비직교 · 불균형 입력에서는 근사다.
    contribution = np.nan
    if "n_runs" in sub and "ss_total" in sub:
        n_runs = float(sub["n_runs"].iloc[0])
        ss_total = float(sub["ss_total"].iloc[0])
        if ss_total > 0 and np.isfinite(mean):
            contribution = 100.0 * n_runs * mean**2 / 4.0 / ss_total

    return {
        "term": sub["term"].iloc[0],
        "effect": mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "std_effect": float(tstat) if np.isfinite(tstat) else np.nan,
        "contribution": contribution,
        "p": p,
        "sign_agree": sign_agree,
        "n_videos": n,
        "I2": i2,
        "Q": q,
        "effect_sd": sd,
    }


def _core(pv: pd.DataFrame) -> pd.DataFrame:
    """한 반응의 항별 요약 + Lenth (Lenth 는 이 반응의 모든 항 평균 효과에 대해)."""
    terms = list(dict.fromkeys(pv["term"]))
    t = pd.DataFrame([_one_term(pv[pv["term"] == term]) for term in terms])
    ln = lenth(t["effect"].to_numpy())
    t["lenth_active"] = ln["active"]
    t["lenth_sme_active"] = ln["sme_active"]
    return t


def _verdict(t: pd.DataFrame) -> pd.Series:
    """active: t 검정이 정의되면 p_holm < 0.05, 정의되지 않으면(p = NaN) Lenth SME 초과.

    active 중 I² ≥ 0.5 또는 같은 방향 비율 < 0.75 → video_dependent. NaN I² 는 영상 의존을
    만들지 않는다. 개별 ME 기준 ``lenth_active`` 는 판정에 쓰지 않는다 (가족 오류가 커진다).
    """
    defined = t["p"].notna()
    active = np.where(
        defined, (t["p_holm"] < ALPHA).fillna(False), t["lenth_sme_active"].astype(bool)
    )
    ratio = t["sign_agree"] / t["n_videos"].where(t["n_videos"] > 0)
    dependent = (t["I2"] >= I2_LIMIT).fillna(False) | (ratio < SIGN_LIMIT).fillna(False)
    return pd.Series(
        np.where(active, np.where(dependent, "video_dependent", "active"), "undetermined"),
        index=t.index,
    )


def summarize_effects(pv: pd.DataFrame) -> pd.DataFrame:
    """한 반응의 항별 표 (§6.2). Holm 은 이 표 안의 항들에 대해서만 한다.

    여러 반응을 한 가족으로 보정하려면 ``summarize_all`` 을 쓴다.
    영상이 1편이거나 영상 간 변동이 0 이면 p · CI · std_effect 는 NaN 이고, 그 항의 판정은
    Lenth 동시 한계(SME)로만 한다. ``lenth_active`` (개별 ME) 는 그림 기준선용 참고 열이다.

    주의: se_within 은 같은 영상 안 실행들의 오차를 독립으로 본다. 실제로는 같은 프레임을
    채점하므로 양의 상관이 있어 se_within 이 과대 추정되고, 따라서 Q · I² 는 하한값이다 (I2_NOTE).
    """
    t = _core(pv)
    t["p_holm"] = _holm(t["p"])
    t["verdict"] = _verdict(t)
    return t[_SUMMARY_COLUMNS]


def summarize_all(pvs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """여러 반응의 요약을 한 긴 표로. Holm 은 반응 × 항 전체에 대해 한 번 한다."""
    parts = []
    for response, pv in pvs.items():
        t = _core(pv)
        t.insert(0, "response", response)
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    t["p_holm"] = _holm(t["p"])
    t["verdict"] = _verdict(t)
    return t[["response", *_SUMMARY_COLUMNS]]


def half_normal_points(effects: pd.Series) -> pd.DataFrame:
    """반정규 확률도 좌표: |e| 오름차순, z = Φ⁻¹(0.5 + 0.5·(i − 0.5)/m)."""
    s = effects.dropna()
    a = s.abs().sort_values(kind="mergesort")
    m = len(a)
    q = stats.norm.ppf(0.5 + 0.5 * (np.arange(1, m + 1) - 0.5) / m) if m else np.array([])
    return pd.DataFrame(
        {
            "term": a.index.tolist(),
            "effect": s.loc[a.index].to_numpy(),
            "abs_effect": a.to_numpy(),
            "z": q,
        }
    )


def center_curvature(df: pd.DataFrame, coded: pd.DataFrame, response: str) -> dict:
    """곡률 신호와 중심점 결정성 (§5.2). 실행별 영상 평균 반응으로 계산한다.

    curvature = 요인점 평균 − 중심점 평균. center_range = 중심점 실행 평균의 max − min
    (0 이면 결정적). 중심점은 오차항에 쓰지 않는다.
    """
    _check_unique(df)
    meta = coded[["run_id", "CenterPt"]]
    part = df[["run_id", response]].merge(meta, on="run_id", how="inner")
    part = part[part[response].notna()]
    ybar = part.groupby(["run_id", "CenterPt"])[response].mean().reset_index()
    fac = ybar.loc[ybar["CenterPt"] == 1, response]
    cen = ybar.loc[ybar["CenterPt"] == 0, response]
    fm = float(fac.mean()) if len(fac) else np.nan
    cm = float(cen.mean()) if len(cen) else np.nan
    return {
        "factorial_mean": fm,
        "center_mean": cm,
        "curvature": fm - cm,
        "center_range": float(cen.max() - cen.min()) if len(cen) else np.nan,
        "n_center": int(len(cen)),
    }


def run_summary(df: pd.DataFrame) -> pd.DataFrame:
    """실행별 요약 (§4.5): 영상 단순 평균(주)과 T_frames 가중 평균(참고, ``*_tw``)."""
    rows = []
    for run_id, sub in df.groupby("run_id", sort=True):
        row = {"run_id": run_id, "n_videos": int(sub["video"].nunique())}
        w = sub["T_frames"].to_numpy(dtype=float)
        for col in ("mis_rate", "miss_rate"):
            y = sub[col].to_numpy(dtype=float)
            ok = np.isfinite(y)
            row[col] = float(y[ok].mean()) if ok.any() else np.nan
            wsum = w[ok].sum()
            row[f"{col}_tw"] = float(np.sum(w[ok] * y[ok]) / wsum) if wsum > 0 else np.nan
        rows.append(row)
    cols = ["run_id", "mis_rate", "miss_rate", "mis_rate_tw", "miss_rate_tw", "n_videos"]
    return pd.DataFrame(rows, columns=cols)
