"""tune.yaml 로드 · 검증 · 파생 인자 · 수준(코드값) 변환."""
from __future__ import annotations

import ast
import dataclasses
import itertools
import operator
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

import lumipet
from lumipet.core.config import Config


class TuneConfigError(ValueError):
    """tune.yaml 검증 실패."""


def _load_tracker_keys() -> set[str]:
    path = Path(lumipet.__file__).parent / "cfg" / "trackers" / "fasttrack.yaml"
    with open(path, encoding="utf-8") as f:
        return set(yaml.safe_load(f)) - {"tracker_type"}


TRACKER_KEYS: set[str] = _load_tracker_keys()

CONFIG_KEYS: set[str] = {f.name for f in dataclasses.fields(Config)}

# 인자로 쓸 수 없는 키와 이유 (§5.3). fixed 에서는 허용한다 (고정은 무해).
FORBIDDEN_FACTORS: dict[str, str] = {
    "threshold": "개체별 임계값이 있으면 전역 threshold 는 무시된다",
    "k": "최근접 1개만 쓰므로 k 는 결과에 영향이 없다",
    "matcher_index_type": "근사 검색 속도 인자라 flat / knn 이면 결과가 같다",
}
FORBIDDEN_PREFIXES: dict[str, str] = {
    "faiss_": "근사 검색 속도 인자라 flat / knn 이면 결과가 같다",
}

DEFAULT_PRESENCE = {
    "weights": "yolo26x.pt",
    "conf": 0.15,
    "cat_class": 15,
    "fill_gap_s": 1.0,
    "min_segment_s": 0.5,
    "short_video_warn_s": 10.0,
}
DEFAULT_RESPONSES = {
    "mis_rate": {"goal": "min", "target": 0.0, "upper": 0.05, "importance": 1.0},
    "miss_rate": {"goal": "min", "target": 0.0, "upper": 0.20, "importance": 1.0},
}
DEFAULT_DESIGN = {"screen": "auto", "center_points": 3, "seed": 0}
DEFAULT_CRITERIA = {
    "reproduce_pp": 2,
    "noninferior_pp": 1,
    "improve_pp": 1,
    "worst_video_pp": 5,
    "robust_ratio": 0.9,
    "robust_radius": 0.10,
}


@dataclass
class Factor:
    name: str
    type: Literal["float", "int", "cat"]
    low: Any = None
    center: Any = None
    high: Any = None
    levels: list | None = None


@dataclass
class Video:
    path: str
    cat: str
    split: Literal["tune", "confirm"] = "tune"
    present: list[tuple[float, float]] | None = None


@dataclass
class Response:
    name: str
    goal: str = "min"
    target: float = 0.0
    upper: float = 0.05
    importance: float = 1.0


@dataclass
class TuneConfig:
    name: str
    fixed: dict = field(default_factory=dict)
    videos: list[Video] = field(default_factory=list)
    presence: dict = field(default_factory=dict)
    factors: dict[str, Factor] = field(default_factory=dict)
    derived: dict[str, str] = field(default_factory=dict)
    responses: dict[str, Response] = field(default_factory=dict)
    design: dict = field(default_factory=dict)
    criteria: dict = field(default_factory=dict)
    run_root: Path = Path("results/tune")

    def resolve(self, coded: dict[str, float]) -> dict[str, Any]:
        """코드값(-1..+1)을 실제 값으로 바꾸고 파생 식을 평가해 최종 설정 dict 를 만든다."""
        values: dict[str, Any] = {}
        for name, fac in self.factors.items():
            x = coded.get(name, 0.0)
            values[name] = _level_value(fac, x)
        env = _base_env(self.fixed)
        env.update(values)
        out = dict(values)
        for key, expr in self.derived.items():
            out[key] = env[key] = _eval_expr(expr, env)
        return _finalize(out)


def _finalize(out: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in out.items() if not k.startswith("gap_")}
    if "min_bbox" in out:
        mb = out.pop("min_bbox")
        out["min_bbox_width"] = out["min_bbox_height"] = mb
    return out


def _base_env(fixed: dict) -> dict[str, Any]:
    env = dataclasses.asdict(Config())
    env.update(fixed)
    return env


def _level_value(fac: Factor, x: float) -> Any:
    if fac.type == "cat":
        if x < 0:
            return fac.levels[0]
        if x > 0:
            return fac.levels[1]
        return fac.center  # 중심점: center 지정값, 없으면 levels[0]
    if x <= 0:
        v = fac.center + (fac.center - fac.low) * x
    else:
        v = fac.center + (fac.high - fac.center) * x
    return int(round(v)) if fac.type == "int" else float(v)


_BIN_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval_expr(expr: str, env: dict[str, Any]) -> Any:
    """이름 · 숫자 · + - * / 만 허용해 평가한다 (eval 미사용)."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise TuneConfigError(f"파생 식 문법 오류: {expr!r}") from e

    def ev(n: ast.AST) -> Any:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise TuneConfigError(f"파생 식 {expr!r} 의 이름 {n.id!r} 을 알 수 없다")
            return env[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN_OPS:
            return _BIN_OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UNARY_OPS:
            return _UNARY_OPS[type(n.op)](ev(n.operand))
        raise TuneConfigError(f"파생 식 {expr!r} 에 허용되지 않는 구문이 있다 (이름 · 숫자 · + - * / 만 가능)")

    return ev(tree)


def _names_in(expr: str) -> set[str]:
    try:
        return {n.id for n in ast.walk(ast.parse(expr, mode="eval")) if isinstance(n, ast.Name)}
    except SyntaxError as e:
        raise TuneConfigError(f"파생 식 문법 오류: {expr!r}") from e


def _is_allowed_factor_key(key: str) -> bool:
    return key in CONFIG_KEYS or key in TRACKER_KEYS or key == "min_bbox" or key.startswith("gap_")


def _forbidden_reason(key: str) -> str | None:
    if key in FORBIDDEN_FACTORS:
        return FORBIDDEN_FACTORS[key]
    for pre, why in FORBIDDEN_PREFIXES.items():
        if key.startswith(pre):
            return why
    return None


def _check_key(key: str, where: str, allow_forbidden: bool) -> None:
    why = _forbidden_reason(key)
    if why and not allow_forbidden:
        raise TuneConfigError(f"{where} 키 {key!r} 는 인자로 쓸 수 없다 (§5.3 제외 표): {why}")
    if not why and not _is_allowed_factor_key(key):
        raise TuneConfigError(f"{where} 키 {key!r} 는 코드가 읽지 않는 키다 (Config · 트래커 · min_bbox · gap_* 만 가능)")


def _parse_factor(name: str, raw: dict) -> Factor:
    if not isinstance(raw, dict) or "type" not in raw:
        raise TuneConfigError(f"인자 {name}: type 이 필요하다")
    t = raw["type"]
    if t == "cat":
        lv = raw.get("levels")
        if not isinstance(lv, list) or len(lv) != 2:
            raise TuneConfigError(f"인자 {name}: cat 은 levels 2개가 필요하다")
        center = raw.get("center", lv[0])
        if not any(center is l or (type(center) is type(l) and center == l) for l in lv):
            raise TuneConfigError(f"인자 {name}: center {center!r} 는 levels {lv} 중 하나여야 한다")
        return Factor(name, "cat", center=center, levels=list(lv))
    if t not in ("float", "int"):
        raise TuneConfigError(f"인자 {name}: type 은 float / int / cat 중 하나여야 한다 (받은 값 {t!r})")
    try:
        low, center, high = (raw[k] for k in ("low", "center", "high"))
    except KeyError as e:
        raise TuneConfigError(f"인자 {name}: {e.args[0]} 가 필요하다") from e
    if not (low < high and low <= center <= high):
        raise TuneConfigError(f"인자 {name}: low <= center <= high (low < high) 이어야 한다 ({low}, {center}, {high})")
    return Factor(name, t, low, center, high)


def _merge(defaults: dict, given: dict | None, where: str) -> dict:
    given = given or {}
    if not isinstance(given, dict):
        raise TuneConfigError(f"{where} 는 매핑이어야 한다")
    return {**defaults, **given}


def load_tune_config(path: str | Path) -> TuneConfig:
    """tune.yaml 을 읽어 기본값을 채우고 검증한다. 영상 경로 존재는 검사하지 않는다."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not raw.get("name"):
        raise TuneConfigError("name 이 필요하다")

    fixed = raw.get("fixed") or {}
    for k in fixed:
        _check_key(k, "fixed", allow_forbidden=True)

    videos = []
    for v in raw.get("videos") or []:
        if "path" not in v or "cat" not in v:
            raise TuneConfigError(f"영상에는 path 와 cat 이 필요하다: {v}")
        split = v.get("split", "tune")
        if split not in ("tune", "confirm"):
            raise TuneConfigError(f"영상 {v['path']}: split 은 tune / confirm 이어야 한다")
        present = v.get("present")
        if present is not None:
            present = [(float(a), float(b)) for a, b in present]
        videos.append(Video(str(v["path"]), str(v["cat"]), split, present))
    if not videos:
        raise TuneConfigError("videos 가 비어 있다")

    factors = {}
    for name, fr in (raw.get("factors") or {}).items():
        _check_key(name, "factors", allow_forbidden=False)
        factors[name] = _parse_factor(name, fr)
    if not factors:
        raise TuneConfigError("factors 가 비어 있다")

    derived = dict(raw.get("derived") or {})
    known = set(factors) | set(fixed) | CONFIG_KEYS | TRACKER_KEYS
    for key, expr in derived.items():
        _check_key(key, "derived", allow_forbidden=False)
        unknown = _names_in(expr) - known - set(derived)
        if unknown:
            raise TuneConfigError(f"파생 식 {key}: 알 수 없는 이름 {sorted(unknown)}")

    resp_raw = raw.get("responses") or {}
    names = list(DEFAULT_RESPONSES) + [n for n in resp_raw if n not in DEFAULT_RESPONSES]
    responses = {}
    for n in names:
        d = _merge(DEFAULT_RESPONSES.get(n, {}), resp_raw.get(n), f"responses.{n}")
        responses[n] = Response(n, **d)

    run_root = Path(raw.get("run_root", "results/tune")) / raw["name"]
    cfg = TuneConfig(
        name=raw["name"],
        fixed=dict(fixed),
        videos=videos,
        presence=_merge(DEFAULT_PRESENCE, raw.get("presence"), "presence"),
        factors=factors,
        derived=derived,
        responses=responses,
        design=_merge(DEFAULT_DESIGN, raw.get("design"), "design"),
        criteria=_merge(DEFAULT_CRITERIA, raw.get("criteria"), "criteria"),
        run_root=run_root,
    )
    _check_threshold_order(cfg)
    return cfg


_ORDER_KEYS = ("threshold_lock", "threshold_candidate", "threshold_hysteresis")


def _check_threshold_order(cfg: TuneConfig) -> None:
    """모든 코너에서 threshold_lock > candidate > hysteresis 인지 확인한다."""
    involved = set(cfg.derived) | {n for e in cfg.derived.values() for n in _names_in(e)}
    involved |= set(cfg.factors)
    if not (involved & set(_ORDER_KEYS)) and not any(n.startswith("gap_") for n in cfg.factors):
        return
    relevant = [
        n for n, f in cfg.factors.items()
        if f.type != "cat" and (n in _ORDER_KEYS or n.startswith("gap_")
                                or any(n in _names_in(e) for e in cfg.derived.values()))
    ]
    for signs in itertools.product((-1.0, 1.0), repeat=len(relevant)):
        out = cfg.resolve(dict(zip(relevant, signs)))
        env = _base_env(cfg.fixed)
        env.update(out)
        lock, cand, hyst = (env[k] for k in _ORDER_KEYS)
        if not (lock > cand > hyst):
            raise TuneConfigError(
                f"임계값 순서 위반 (threshold_lock > threshold_candidate > threshold_hysteresis 이어야 한다): "
                f"코너 {dict(zip(relevant, signs))} 에서 lock={lock:.4g}, candidate={cand:.4g}, hysteresis={hyst:.4g}"
            )


def check_db_labels(cfg: TuneConfig, labels: set[str]) -> None:
    """영상의 정답 cat 이 DB 라벨에 없으면 오류 (오타가 결과를 조용히 오염시키는 것을 막는다)."""
    missing = sorted({v.cat for v in cfg.videos} - set(labels))
    if missing:
        raise TuneConfigError(f"DB 에 없는 정답 라벨: {missing} (DB 라벨: {sorted(labels)})")


def write_template(dest: Path) -> None:
    """주석 달린 tune.yaml 템플릿을 dest 에 복사한다."""
    src = Path(__file__).parent / "cfg" / "template.yaml"
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
