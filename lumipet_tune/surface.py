"""반응표면 · 만족도 · 파레토 · 추천 (스펙 §6.4).

모형 (반응마다)
    (실행, 영상) 행 하나가 관측 하나다. 항 = 절편 + 1차 + 모든 2요인 곱 + 제곱(코드 수준이 3개 이상인
    인자만) + 영상 고정효과(처리 대비 더미, 첫 영상이 기준). ``statsmodels.GLM(Binomial,
    var_weights=T_frames)`` 을 ``scale="X2"`` 로 적합한다 (준이항 — 프레임 상관에 따른 과산포를
    Pearson χ²/자유도 φ 로 흡수, §4.4). 중심점 반복도 일반 실행으로 들어가며 순수 오차로 따로 쓰지
    않는다. 고전적 적합결여 검정은 하지 않는다 (§5.2) — 적합은 교차검증 진단과 확인 실행으로 본다.

연속성 보정
    mis_rate 는 0 이 흔하다. 어떤 영상의 모든 실행이 0 이면 그 영상 효과가 −∞ 로 발산(준분리)한다.
    원자료 적합이 예외 · 미수렴 · 분리 경고 · 적합값이 경계(1e-8 미만 / 1−1e-8 초과)에 붙으면
    y' = (y·T + 0.5)/(T + 1), 가중치 T + 1 로 다시 적합한다 (프레임 수에 0.5 를 더한 경험 로짓 보정).
    T 가 수백 프레임 이상이면 비율 변화는 0.5/(T+1) 이하다. ``diagnostics["adjusted"]`` 에 기록하고,
    교차검증 재적합도 같은 보정을 쓴다.

예측 (``predict``)
    점 x 의 값은 영상 효과를 평균으로 주변화한 **영상 평균** m(x) = (1/V) Σ_v expit(η_v(x)) 이다
    (§4.5 영상별 비율의 단순 평균과 같은 척도).

    구간은 "같은 튜닝 영상들에서 x 로 새로 한 번 실행했을 때의 영상 평균 Ȳ" 에 대한 95% 예측구간이다
    (§6.5 모형 재현 검증이 이것과 비교한다). 델타법:

    - 추정 불확실성: g = ∂m/∂β = (1/V) Σ_v μ_v(1−μ_v)·z_v(x) (z_v = 그 영상 행의 설계 벡터),
      Var(m̂) = gᵀ Σ̂ g (Σ̂ = X2 척도의 공분산).
    - 새 실행의 잔차: 영상끼리 독립, Var(y_v) = φ μ_v(1−μ_v)/T_v 이므로 영상 평균에 (1/V²) Σ_v 그 값.
    - Var(Ȳ − m̂) = 두 항의 합. 이를 m 의 로짓 척도로 옮겨(÷ (m(1−m))²) logit(m) ± t_{0.975, df} ·
      sd 를 만든 뒤 expit 로 되돌린다 (링크 척도 구간 → 역변환, 0~1 밖으로 나가지 않음).
      φ 를 추정하므로 정규 대신 잔차 자유도의 t 분위수를 쓴다.

    부트스트랩 대신 델타법을 쓴 이유: 격자가 수십만 점이라 행렬곱 한 번으로 벡터화되어야 한다.
    준이항 분산 형태로 생성한 합성 자료에서 실제 포함률을 시드 고정 테스트로 검증한다
    (``tests/tune/test_surface.py::test_pi_coverage_of_new_run_mean``).

진단 (``diagnostics``, 처음 접근할 때 계산 후 캐시)
    - ``r2``, ``r2_adj``: 실행 단위 영상 평균(관측) 대 같은 행들의 적합 평균. 수정 R² 의 모수 수는
      x 항 수 (영상 효과는 실행 평균에서 상쇄되므로 제외). 관측은 보정 전 원자료 y 다.
    - ``r2_pred``: PRESS — 실행 하나(그 실행의 영상 전부)를 빼고 같은 항으로 재적합, 뺀 실행의 영상
      평균을 예측.
    - ``lovo_rmse``: 영상 하나를 빼고 재적합, 그 영상의 실행별 비율을 (영상 효과를 모르므로) 남은 영상의
      주변 평균으로 예측. 뺀 (실행, 영상) 전체의 제곱오차를 모아 RMSE. 영상별 값은
      ``lovo_rmse_per_video``.
    - ``needs_space_filling`` = ``r2_pred < 0.7`` 또는 ``lovo_rmse`` > 0.2·(관측 실행 평균의 최대 − 최소).
      진단값을 계산할 수 없으면(NaN) 보수적으로 True.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit, logit

from lumipet_tune.config import Response

MAX_GRID = 200_000
_EDGE = 1e-8
_CLIP = 1e-12


# --- 설계 행렬 ---------------------------------------------------------------------------


def _term_specs(factors: list[str], x: np.ndarray) -> list[tuple[str, tuple[int, ...]]]:
    """(항 이름, 인자 번호) — 1차, 2요인 곱 ``A:B``, 제곱 ``A^2`` (수준이 3개 이상인 인자만)."""
    specs: list[tuple[str, tuple[int, ...]]] = [(f, (i,)) for i, f in enumerate(factors)]
    for i, j in itertools.combinations(range(len(factors)), 2):
        specs.append((f"{factors[i]}:{factors[j]}", (i, j)))
    for i, f in enumerate(factors):
        if len(np.unique(np.round(x[:, i], 9))) > 2:
            specs.append((f"{f}^2", (i, i)))
    return specs


def _xpart(x: np.ndarray, specs) -> np.ndarray:
    """절편 + x 항 열 (n × (1 + 항 수))."""
    cols = [np.ones(len(x))] + [np.prod(x[:, list(idx)], axis=1) for _, idx in specs]
    return np.column_stack(cols)


def _dummies(vidx: np.ndarray, n_videos: int) -> np.ndarray:
    """영상 처리 대비 더미 (기준 = 0번 영상), n × (V − 1)."""
    return (vidx[:, None] == np.arange(1, n_videos)[None, :]).astype(float)


def _adjust(y: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (y * t + 0.5) / (t + 1.0), t + 1.0


def _glm(design: np.ndarray, y: np.ndarray, t: np.ndarray, adjust: bool):
    """준이항 GLM 적합. adjust=False 면 원자료를 먼저 시도하고 실패 시 보정, True 면 바로 보정.

    반환: (결과, 보정 여부).
    """
    if not adjust:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = sm.GLM(y, design, family=sm.families.Binomial(), var_weights=t).fit(scale="X2")
            separated = any("separation" in str(w.message).lower() for w in caught)
            mu = res.fittedvalues
            edge = bool(np.any(mu < _EDGE) or np.any(mu > 1 - _EDGE))
            ok = bool(res.converged) and not separated and not edge and np.all(np.isfinite(res.params))
        except Exception:  # noqa: BLE001 — 수치 실패는 보정 재적합으로 넘긴다
            ok = False
        if ok:
            return res, False
    ya, ta = _adjust(y, t)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.GLM(ya, design, family=sm.families.Binomial(), var_weights=ta).fit(scale="X2")
    return res, True


# --- 모형 --------------------------------------------------------------------------------


@dataclass
class SurfaceModel:
    """반응 하나의 2차 표면 + 영상 고정효과 (모듈 docstring 참조)."""

    response: str
    factors: list[str]
    terms: list[str]
    videos: list[str]
    params: np.ndarray
    cov: np.ndarray
    scale: float
    df_resid: float
    converged: bool
    adjusted: bool
    T_video: np.ndarray
    run_s2: float
    run_df: float
    _specs: list = field(repr=False)
    _x: np.ndarray = field(repr=False)
    _vidx: np.ndarray = field(repr=False)
    _y: np.ndarray = field(repr=False)
    _t: np.ndarray = field(repr=False)
    _run: np.ndarray = field(repr=False)
    _diag: dict | None = field(default=None, repr=False)

    # 내부 계산 -------------------------------------------------------------

    @property
    def _px(self) -> int:
        return 1 + len(self._specs)

    def _grid_x(self, coded_grid: pd.DataFrame) -> np.ndarray:
        return coded_grid[self.factors].to_numpy(dtype=float)

    def _eta(self, fx: np.ndarray, params: np.ndarray, n_videos: int) -> np.ndarray:
        """G × V 링크 값. params = [x 부분, 영상 효과(V−1)]."""
        base = fx @ params[: self._px]
        alpha = np.concatenate([[0.0], params[self._px :]])
        return base[:, None] + alpha[None, :n_videos]

    # 공개 API --------------------------------------------------------------

    def predict_per_video(self, coded_grid: pd.DataFrame) -> pd.DataFrame:
        """격자 점 × 영상별 예측 비율. 열 ``grid`` (coded_grid 의 인덱스), ``video``, ``mean``."""
        fx = _xpart(self._grid_x(coded_grid), self._specs)
        mu = expit(self._eta(fx, self.params, len(self.videos)))
        return pd.DataFrame(
            {
                "grid": np.repeat(coded_grid.index.to_numpy(), len(self.videos)),
                "video": np.tile(self.videos, len(coded_grid)),
                "mean": mu.ravel(),
            }
        )

    def predict(self, coded_grid: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
        """영상 평균 예측과 새 실행 영상 평균의 예측구간. 열 ``mean, pi_low, pi_high``."""
        V = len(self.videos)
        fx = _xpart(self._grid_x(coded_grid), self._specs)
        mu = expit(self._eta(fx, self.params, V))  # G × V
        w = mu * (1.0 - mu)
        m = mu.mean(axis=1)
        grad = np.hstack([fx * w.mean(axis=1, keepdims=True), w[:, 1:] / V])
        var_fit = np.einsum("gi,ij,gj->g", grad, self.cov, grad)
        var_new = (self.scale * w / self.T_video[None, :]).sum(axis=1) / V**2
        mc = np.clip(m, _CLIP, 1 - _CLIP)
        jac2 = (mc * (1.0 - mc)) ** 2  # 확률 → 로짓 척도 분산 변환
        var_new_l = np.maximum(var_new / jac2, self.run_s2)
        sd = np.sqrt(np.maximum(var_fit / jac2 + var_new_l, 0.0))
        q = stats.t.ppf(0.5 + level / 2, self.run_df)
        lm = logit(mc)
        return pd.DataFrame(
            {"mean": m, "pi_low": expit(lm - q * sd), "pi_high": expit(lm + q * sd)},
            index=coded_grid.index,
        )

    @property
    def diagnostics(self) -> dict:
        if self._diag is None:
            self._diag = self._compute_diagnostics()
        return self._diag

    # 진단 ------------------------------------------------------------------

    def _refit(self, keep: np.ndarray, vidx: np.ndarray, n_videos: int):
        """같은 항 · 같은 보정으로 재적합. 반환 (모수, 본 적합에 없던 보정이 필요했는지)."""
        design = np.hstack([_xpart(self._x[keep], self._specs), _dummies(vidx, n_videos)])
        res, adjusted = _glm(design, self._y[keep], self._t[keep], adjust=self.adjusted)
        return np.asarray(res.params), adjusted and not self.adjusted

    def _compute_diagnostics(self) -> dict:
        V = len(self.videos)
        runs = list(dict.fromkeys(self._run))
        fx_all = _xpart(self._x, self._specs)
        mu_all = expit(self._eta(fx_all, self.params, V)[np.arange(len(self._y)), self._vidx])
        obs = np.array([self._y[self._run == r].mean() for r in runs])
        fit = np.array([mu_all[self._run == r].mean() for r in runs])
        ss_tot = float(((obs - obs.mean()) ** 2).sum())
        n, p = len(runs), len(self._specs)

        def r2_of(sse: float) -> float:
            return 1.0 - sse / ss_tot if ss_tot > 0 else float("nan")

        r2 = r2_of(float(((obs - fit) ** 2).sum()))
        r2_adj = 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1) if n - p - 1 > 0 else float("nan")

        # PRESS: 실행 하나 빼기
        refit_adjusted = 0
        press = 0.0
        for k, r in enumerate(runs):
            out = self._run == r
            try:
                params, extra = self._refit(~out, self._vidx[~out], V)
                refit_adjusted += extra
                eta = self._eta(fx_all[out], params, V)[np.arange(out.sum()), self._vidx[out]]
                press += (obs[k] - expit(eta).mean()) ** 2
            except Exception:  # noqa: BLE001
                press = float("nan")
                break
        r2_pred = r2_of(press)

        # 영상 하나 빼기: 남은 영상의 주변 평균으로 뺀 영상의 비율을 예측
        sq, per_video = [], {}
        for v, name in enumerate(self.videos):
            out = self._vidx == v
            rest = [u for u in range(V) if u != v]
            remap = np.full(V, -1)
            remap[rest] = np.arange(V - 1)
            try:
                params, extra = self._refit(~out, remap[self._vidx[~out]], V - 1)
                refit_adjusted += extra
                pred = expit(self._eta(fx_all[out], params, V - 1)).mean(axis=1)
                yv = self._y[out]
                err = (yv - yv.mean()) - (pred - pred.mean())  # 영상 수준 차이는 빼고 모양만
                sq.extend((err**2).tolist())
                per_video[name] = float(np.sqrt(np.mean(err**2)))
            except Exception:  # noqa: BLE001
                per_video[name] = float("nan")
        failed = any(np.isnan(x) for x in per_video.values())
        lovo = float("nan") if failed or not sq else float(np.sqrt(np.mean(sq)))

        spread = float(obs.max() - obs.min())
        needs = bool(
            np.isnan(r2_pred) or np.isnan(lovo) or r2_pred < 0.7 or lovo > 0.2 * spread
        )
        return {
            "r2": float(r2),
            "r2_adj": float(r2_adj),
            "r2_pred": float(r2_pred),
            "lovo_rmse": lovo,
            "lovo_rmse_per_video": per_video,
            "response_range": spread,
            "needs_space_filling": needs,
            "converged": self.converged,
            "adjusted": self.adjusted,
            "refit_adjusted": int(refit_adjusted),
            "run_s2": float(self.run_s2),
            "run_df": float(self.run_df),
            "scale": float(self.scale),
            "n_runs": n,
            "n_videos": V,
            "terms": list(self.terms),
        }


def _run_scale(run: np.ndarray, y: np.ndarray, t: np.ndarray, mu: np.ndarray, p_x: int):
    """실행 평균 잔차의 로짓 척도 분산 s²_run 과 자유도 (n_runs − p_x − 1, 하한 1).

    관측 · 적합 실행 평균 모두 연속성 규칙과 같은 사상 c(u) = (u·T̄ + 0.5)/(T̄ + 1) 로 0/1 에서
    떼어낸 뒤 로짓 차이를 잰다 (T̄ = 그 실행의 평균 T).
    """
    runs = list(dict.fromkeys(run))
    res = []
    for r in runs:
        sel = run == r
        tb = t[sel].mean()
        c = lambda u: (u * tb + 0.5) / (tb + 1.0)  # noqa: E731
        res.append(logit(c(y[sel].mean())) - logit(c(mu[sel].mean())))
    df = max(len(runs) - p_x - 1, 1)
    return float(np.sum(np.square(res)) / df), float(df)


def fit_surface(df: pd.DataFrame, coded: pd.DataFrame, response: str, factors: list[str]) -> SurfaceModel:
    """runs (실행, 영상) 행을 coded 와 run_id 로 이어 반응 하나의 2차 표면을 적합한다.

    요인점 · 축점 · 중심점 행을 모두 쓴다. 반응이 NaN 인 행은 뺀다.
    """
    data = df.merge(coded[["run_id", *factors]], on="run_id", how="inner")
    data = data[data[response].notna()].reset_index(drop=True)
    if data.empty:
        raise ValueError(f"{response}: coded 와 이어지는 관측이 없다")
    videos = list(dict.fromkeys(data["video"]))
    vmap = {v: i for i, v in enumerate(videos)}
    vidx = data["video"].map(vmap).to_numpy()
    x = data[factors].to_numpy(dtype=float)
    y = data[response].to_numpy(dtype=float)
    t = data["T_frames"].to_numpy(dtype=float)
    specs = _term_specs(factors, x)
    design = np.hstack([_xpart(x, specs), _dummies(vidx, len(videos))])
    if len(y) <= design.shape[1]:
        raise ValueError(f"{response}: 관측 {len(y)}개로 모수 {design.shape[1]}개를 추정할 수 없다")
    res, adjusted = _glm(design, y, t, adjust=False)
    t_video = np.array([t[vidx == i].mean() for i in range(len(videos))])
    run_s2, run_df = _run_scale(data["run_id"].to_numpy(), y, t, np.asarray(res.fittedvalues), 1 + len(specs))
    return SurfaceModel(
        response=response,
        factors=list(factors),
        terms=[name for name, _ in specs],
        videos=videos,
        params=np.asarray(res.params, dtype=float),
        cov=np.asarray(res.cov_params(), dtype=float),
        scale=float(res.scale),
        df_resid=float(res.df_resid),
        converged=bool(res.converged),
        adjusted=adjusted,
        T_video=t_video,
        run_s2=run_s2,
        run_df=run_df,
        _specs=specs,
        _x=x,
        _vidx=vidx,
        _y=y,
        _t=t,
        _run=data["run_id"].to_numpy(),
    )


# --- 만족도 · 파레토 ------------------------------------------------------------------------


def desirability(value, target: float, upper: float):
    """최소화 반응의 Derringer–Suich 만족도 (가중 지수 1).

    ``value ≤ target`` → 1, ``≥ upper`` → 0, 사이는 선형. 배열을 넣으면 배열, 스칼라면 float.
    """
    if not upper > target:
        raise ValueError(f"upper({upper}) 는 target({target}) 보다 커야 한다")
    v = np.asarray(value, dtype=float)
    d = np.clip((upper - v) / (upper - target), 0.0, 1.0)
    d = np.where(np.isnan(v), np.nan, d)
    return float(d) if d.ndim == 0 else d


def _composite_arr(ds: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """가중 기하평균 (벡터). 하나라도 0 이면 0."""
    stack = np.stack([np.asarray(d, dtype=float) for d in ds])
    w = np.asarray(weights, dtype=float).reshape(-1, *([1] * (stack.ndim - 1)))
    with np.errstate(divide="ignore"):
        logs = np.where(stack > 0, np.log(np.where(stack > 0, stack, 1.0)), -np.inf)
    out = np.exp((w * logs).sum(axis=0) / w.sum())
    zero = (stack == 0).any(axis=0)
    return np.where(zero, 0.0, out)


def composite(ds: dict[str, float], importance: dict[str, float]) -> float:
    """만족도들의 중요도 가중 기하평균 D. 하나라도 0 이면 0. 중요도가 없는 반응은 1."""
    keys = list(ds)
    return float(_composite_arr([np.asarray(ds[k]) for k in keys], [importance.get(k, 1.0) for k in keys]))


def pareto_front(points: pd.DataFrame, a: str = "mis_rate", b: str = "miss_rate") -> pd.DataFrame:
    """두 열 모두 최소화 기준의 비지배 점. ``a`` 오름차순, 같은 (a, b) 는 한 번만. 원래 인덱스 유지."""
    p = points.dropna(subset=[a, b]).sort_values([a, b], kind="mergesort")
    p = p.drop_duplicates(subset=[a, b], keep="first")
    keep, best = [], np.inf
    for idx, vb in zip(p.index, p[b].to_numpy()):
        if vb < best:
            keep.append(idx)
            best = vb
    return p.loc[keep]


# --- 추천 --------------------------------------------------------------------------------


def make_grid(factors: list[str], grid_step: float = 0.05, max_points: int = MAX_GRID):
    """[−1, 1]^m 격자와 실제 사용한 간격. 점 수가 max_points 를 넘으면 간격을 넓힌다."""
    m = len(factors)
    n = int(round(2.0 / grid_step)) + 1
    if n**m > max_points:
        n = int(np.floor(max_points ** (1.0 / m) + 1e-9))
        while n**m > max_points:
            n -= 1
    n = max(n, 2)
    axis = np.round(np.linspace(-1.0, 1.0, n), 10)
    pts = np.array(list(itertools.product(axis, repeat=m))) if m else np.zeros((1, 0))
    return pd.DataFrame(pts, columns=factors), 2.0 / (n - 1)


def _d_matrix(means: dict[str, np.ndarray], responses: dict[str, Response]) -> np.ndarray:
    names = list(responses)
    ds = [desirability(means[r], responses[r].target, responses[r].upper) for r in names]
    return _composite_arr(ds, [responses[r].importance for r in names])


def recommend(
    models: dict[str, SurfaceModel],
    factors: list[str],
    responses: dict[str, Response],
    grid_step: float = 0.05,
    robust: bool = False,
    per_video: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """모형 위 격자에서 추천 후보 (§6.4).

    - ``max_D``: 영상 평균 예측의 종합 만족도 D 최대.
    - ``mis_first``: 예측 mis_rate ≤ mis_rate 상한인 점 중 예측 miss_rate 최소.
    - ``miss_first``: 예측 miss_rate ≤ miss_rate 상한인 점 중 예측 mis_rate 최소.
    - ``robust=True`` → ``max_D_robust``: 영상별 예측으로 낸 D 의 25 백분위 최대 (``D_q25`` 열 추가).
      ``per_video`` 를 주면 그것을 쓴다 — 열 ``grid`` (``make_grid`` 행 번호), ``video``, 반응별 열.
      없으면 각 모형의 ``predict_per_video`` 로 계산한다.

    만족하는 점이 없는 후보는 값이 NaN 이고 ``note`` 에 이유를 적는다. 같은 값이면 격자 앞쪽 점.
    열: candidate, ``<인자>_coded``, 반응별 ``<r>_mean/_pi_low/_pi_high``, D, note, grid_step.
    실제 값 변환은 호출자 몫이다 (TuneConfig.resolve).
    """
    for name, r in responses.items():
        if r.goal != "min":
            raise NotImplementedError(f"{name}: goal={r.goal!r} 는 지원하지 않는다 (min 만)")
        if name not in models:
            raise KeyError(f"{name} 모형이 없다")
    for need in ("mis_rate", "miss_rate"):
        if need not in responses:
            raise KeyError(f"추천에는 {need} 반응이 필요하다")

    grid, step = make_grid(factors, grid_step)
    preds = {r: models[r].predict(grid) for r in responses}
    means = {r: preds[r]["mean"].to_numpy() for r in responses}
    D = _d_matrix(means, responses)

    dq = None
    if robust:
        if per_video is None:
            per_video = models[next(iter(responses))].predict_per_video(grid)[["grid", "video"]]
            for r in responses:
                per_video[r] = models[r].predict_per_video(grid)["mean"].to_numpy()
        pv = {r: per_video.pivot(index="grid", columns="video", values=r).loc[grid.index].to_numpy()
              for r in responses}
        dq = np.percentile(_d_matrix(pv, responses), 25, axis=1)

    def constrained(limit_r: str, obj_r: str):
        ok = means[limit_r] <= responses[limit_r].upper
        if not ok.any():
            return None, f"예측 {limit_r} ≤ {responses[limit_r].upper} 를 만족하는 격자 점이 없다"
        obj = np.where(ok, means[obj_r], np.inf)
        return int(np.argmin(obj)), ""

    picks: list[tuple[str, int | None, str]] = []
    i = int(np.argmax(D))
    picks.append(("max_D", i, "" if D[i] > 0 else "모든 격자 점에서 D = 0"))
    picks.append(("mis_first", *constrained("mis_rate", "miss_rate")))
    picks.append(("miss_first", *constrained("miss_rate", "mis_rate")))
    if robust:
        j = int(np.argmax(dq))
        picks.append(("max_D_robust", j, "" if dq[j] > 0 else "모든 격자 점에서 영상별 D 하위 25% = 0"))

    rows = []
    for cand, idx, note in picks:
        row: dict = {"candidate": cand}
        for f in factors:
            row[f"{f}_coded"] = float(grid[f].iloc[idx]) if idx is not None else np.nan
        for r in responses:
            for c in ("mean", "pi_low", "pi_high"):
                row[f"{r}_{c}"] = float(preds[r][c].iloc[idx]) if idx is not None else np.nan
        row["D"] = float(D[idx]) if idx is not None else np.nan
        if robust:
            row["D_q25"] = float(dq[idx]) if idx is not None else np.nan
        row["note"] = note
        row["grid_step"] = step
        rows.append(row)
    return pd.DataFrame(rows)
