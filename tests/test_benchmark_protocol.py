"""배포 벤치마크 평가 프로토콜.

운영이 개체별 임계값으로 판정하므로(커밋 e0aed17) 지표도 개체별로 계산해 평균한다.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from reid.benchmark import BenchmarkSet, evaluate
from reid.benchmark.protocol import resample_track_indices as build_resample
from reid.benchmark.protocol import resample_stratified as build_stratified


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _make(tmp_path, rows, gallery_rows, split="val"):
    split_dir = tmp_path / split
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    gdir = tmp_path / "gallery"
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "gallery.jsonl").write_text(
        "\n".join(json.dumps(r) for r in gallery_rows), encoding="utf-8")
    return BenchmarkSet.load(split_dir)


def _simple_case():
    """부트스트랩 검증용 최소 데이터. 트랙 2개, 개체 2마리."""
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    bench = _make(
        tmp,
        _rows([("v", i * 3, 1, "lulu") for i in range(20)] +
              [("v", i * 3, 2, "momo") for i in range(20)]),
        [{"file": "l.png", "label": "lulu"}, {"file": "m.png", "label": "momo"}],
    )
    q = np.array([_unit([1, 0])] * 20 + [_unit([0, 1])] * 20, dtype=np.float32)
    g = np.array([_unit([1, 0]), _unit([0, 1])], dtype=np.float32)
    return bench, q, g


def _rows(specs):
    """specs = [(video, frame, track, label), ...]"""
    return [{"video": v, "frame": f, "track_id": t, "label": lab,
             "file": f"crops/{v}/f{f:06d}_t{t:03d}.png",
             "bbox": [0, 0, 10, 10], "conf": 0.9, "weight": 1.0}
            for v, f, t, lab in specs]


def test_perfect_separation_gives_full_tar(tmp_path):
    """정탐이 갤러리와 정확히 일치하고 오탐이 직교하면 TAR 100%."""
    bench = _make(
        tmp_path,
        _rows([("v", i, 1, "lulu") for i in range(40)] +
              [("v", i, 2, "momo") for i in range(40)]),
        [{"file": "l.png", "label": "lulu"}, {"file": "m.png", "label": "momo"}],
    )
    q = np.array([_unit([1, 0])] * 40 + [_unit([0, 1])] * 40, dtype=np.float32)
    g = np.array([_unit([1, 0]), _unit([0, 1])], dtype=np.float32)

    res = evaluate(bench, q, g, bench.gallery_labels, far=0.01, min_samples=10)

    assert res["deploy_tar_far1"] == pytest.approx(1.0)
    assert res["deploy_auc"] == pytest.approx(1.0)
    assert res["deploy_n_ids"] == 2
    assert set(res["per_identity"]) == {"lulu", "momo"}


def test_unknown_counts_as_impostor_for_every_identity(tmp_path):
    """미등록 개체는 모든 등록 개체의 오탐 표본이다. genuine 에는 절대 들어가지 않는다."""
    bench = _make(
        tmp_path,
        _rows([("v", i, 1, "lulu") for i in range(40)] +
              [("v", i, 9, "unknown_a") for i in range(40)]),
        [{"file": "l.png", "label": "lulu"}],
    )
    # unknown 이 lulu 갤러리와 상당히 닮은 경우 -> TAR 이 떨어져야 한다
    q = np.array([_unit([1, 0])] * 40 + [_unit([0.97, 0.24])] * 40, dtype=np.float32)
    g = np.array([_unit([1, 0])], dtype=np.float32)

    res = evaluate(bench, q, g, bench.gallery_labels, far=0.01, min_samples=10)

    assert res["deploy_n_ids"] == 1
    assert res["per_identity"]["lulu"]["n_impostor"] == 40
    assert res["per_identity"]["lulu"]["n_genuine"] == 40


def test_single_identity_split_cannot_define_threshold(tmp_path):
    """질의가 한 개체뿐이면 오탐 표본이 없어 임계값을 정의할 수 없다.

    예전에는 갤러리에서 그 개체를 빼고 채점하는 대용법을 썼는데, genuine 은
    gallery[L] 척도이고 impostor 는 다른 갤러리 척도라 서로 비교할 수 없었다.
    """
    bench = _make(
        tmp_path,
        _rows([("white_01", i, 1, "white") for i in range(40)]),
        [{"file": "w.png", "label": "white"}, {"file": "l.png", "label": "lulu"}],
        split="test",
    )
    q = np.array([_unit([1, 0])] * 40, dtype=np.float32)
    g = np.array([_unit([1, 0]), _unit([0, 1])], dtype=np.float32)

    with pytest.raises(ValueError, match="오탐"):
        evaluate(bench, q, g, bench.gallery_labels, far=0.01, min_samples=10)


def test_identity_below_min_samples_is_excluded(tmp_path):
    """표본이 모자란 개체가 평균을 흔들면 안 된다. titi 는 영상 후반에만 나온다."""
    bench = _make(
        tmp_path,
        _rows([("v", i, 1, "lulu") for i in range(40)] +
              [("v", i, 2, "titi") for i in range(5)]),
        [{"file": "l.png", "label": "lulu"}, {"file": "t.png", "label": "titi"}],
    )
    q = np.array([_unit([1, 0])] * 40 + [_unit([0, 1])] * 5, dtype=np.float32)
    g = np.array([_unit([1, 0]), _unit([0, 1])], dtype=np.float32)

    res = evaluate(bench, q, g, bench.gallery_labels, far=0.01, min_samples=30)

    assert res["deploy_n_ids"] == 1
    assert "titi" not in res["per_identity"]
    assert "lulu" in res["per_identity"]


def test_no_eligible_identity_raises(tmp_path):
    """전부 표본 부족이면 지표가 무의미하다. 조용히 0을 돌려주면 안 된다."""
    bench = _make(
        tmp_path,
        _rows([("v", i, 1, "lulu") for i in range(5)]),
        [{"file": "l.png", "label": "lulu"}],
    )
    q = np.array([_unit([1, 0])] * 5, dtype=np.float32)
    g = np.array([_unit([1, 0])], dtype=np.float32)

    with pytest.raises(ValueError, match="표본"):
        evaluate(bench, q, g, bench.gallery_labels, far=0.01, min_samples=30)


def test_gallery_identity_absent_from_queries_is_skipped(tmp_path):
    """chuchu 는 영상에 없다. 갤러리에는 있어도 genuine 표본이 없으니 평균에서 빠진다."""
    bench = _make(
        tmp_path,
        _rows([("v", i, 1, "lulu") for i in range(40)] +
              [("v", i, 2, "momo") for i in range(40)]),
        [{"file": "l.png", "label": "lulu"}, {"file": "m.png", "label": "momo"},
         {"file": "c.png", "label": "chuchu"}],
    )
    q = np.array([_unit([1, 0, 0])] * 40 + [_unit([0, 1, 0])] * 40, dtype=np.float32)
    g = np.array([_unit([1, 0, 0]), _unit([0, 1, 0]), _unit([0, 0, 1])], dtype=np.float32)

    res = evaluate(bench, q, g, bench.gallery_labels, far=0.01, min_samples=10)

    assert "chuchu" not in res["per_identity"]
    assert res["deploy_n_ids"] == 2


# --- 트랙 단위 부트스트랩 신뢰구간 ----------------------------------------
# 한 트랙 안의 프레임은 서로 독립이 아니다. 프레임을 개별 재표본하면 신뢰구간이
# 과소평가되어 없는 차이를 유의하다고 읽게 된다. 실효 표본은 크롭이 아니라 트랙이다.

def test_resample_track_indices_keeps_tracks_whole():
    """재표본 결과는 언제나 완전한 트랙들의 합집합이어야 한다."""
    groups = [[0, 1, 2], [3, 4], [5]]
    rng = np.random.default_rng(0)

    for _ in range(20):
        idx = list(build_resample(groups, rng))
        for g in groups:
            present = [i for i in g if i in idx]
            assert present == [] or len(present) % len(g) == 0 or set(g) <= set(idx)


def test_resample_track_indices_draws_track_count_with_replacement():
    groups = [[0, 1, 2], [3, 4], [5]]
    rng = np.random.default_rng(1)
    sizes = {len(build_resample(groups, rng)) for _ in range(30)}
    # 3개 트랙을 복원추출하므로 총 길이는 트랙 크기 조합에 따라 달라진다
    assert len(sizes) > 1
    assert all(1 <= s <= 9 for s in sizes)


def test_evaluate_without_bootstrap_has_no_ci():
    bench, q, g = _simple_case()
    res = evaluate(bench, q, g, bench.gallery_labels, far=0.01, min_samples=10)
    assert "deploy_tar_far1_ci" not in res


def test_evaluate_with_bootstrap_reports_interval():
    bench, q, g = _simple_case()
    res = evaluate(bench, q, g, bench.gallery_labels, far=0.01, min_samples=10,
                   bootstrap=50, seed=0)

    lo, hi = res["deploy_tar_far1_ci"]
    assert lo <= res["deploy_tar_far1"] <= hi
    assert "deploy_eer_ci" in res and "deploy_auc_ci" in res


def test_evaluate_bootstrap_is_reproducible():
    bench, q, g = _simple_case()
    kw = dict(far=0.01, min_samples=10, bootstrap=50, seed=7)
    a = evaluate(bench, q, g, bench.gallery_labels, **kw)
    b = evaluate(bench, q, g, bench.gallery_labels, **kw)
    assert a["deploy_tar_far1_ci"] == b["deploy_tar_far1_ci"]


# --- 코드 리뷰 반영 (2026-08-26) ------------------------------------------

def test_impostor_uses_cross_identity_queries_even_without_unknown(tmp_path):
    """미등록 라벨이 없어도 다른 등록 개체 질의가 있으면 그것을 오탐으로 써야 한다.

    갤러리에서 L 을 빼고 채점하면 genuine 은 gallery[L] 척도, impostor 는 다른 갤러리
    척도가 되어 서로 비교할 수 없다. 개체마다 점수 척도가 다르다는 것이 애초에
    개체별 임계값을 도입한 이유다(커밋 e0aed17).
    """
    # 개체별 질의 수를 다르게 둬야 두 분기가 구분된다.
    # 교차 개체 방식: lulu 의 오탐 = momo 질의 25개
    # leave-one-out : lulu 의 오탐 = lulu 자신의 질의 40개
    bench = _make(
        tmp_path,
        _rows([("a", i, 1, "lulu") for i in range(40)] +
              [("b", i, 2, "momo") for i in range(25)]),
        [{"file": "l.png", "label": "lulu"}, {"file": "m.png", "label": "momo"}],
        split="test",
    )
    q = np.array([_unit([1, 0])] * 40 + [_unit([0, 1])] * 25, dtype=np.float32)
    g = np.array([_unit([1, 0]), _unit([0, 1])], dtype=np.float32)

    assert bench.has_unknown is False
    res = evaluate(bench, q, g, bench.gallery_labels, far=0.01, min_samples=10)

    assert res["per_identity"]["lulu"]["n_impostor"] == 25, "momo 질의가 lulu 의 오탐이어야 한다"
    assert res["per_identity"]["momo"]["n_impostor"] == 40


def test_identity_without_impostor_queries_is_skipped(tmp_path):
    """오탐 표본이 없으면 임계값을 정의할 수 없다. 척도가 다른 대용값을 쓰지 않는다."""
    bench = _make(
        tmp_path,
        _rows([("a", i, 1, "lulu") for i in range(40)]),
        [{"file": "l.png", "label": "lulu"}, {"file": "m.png", "label": "momo"}],
        split="test",
    )
    q = np.array([_unit([1, 0])] * 40, dtype=np.float32)
    g = np.array([_unit([1, 0]), _unit([0, 1])], dtype=np.float32)

    with pytest.raises(ValueError, match="표본"):
        evaluate(bench, q, g, bench.gallery_labels, far=0.01, min_samples=10)


def test_resample_stratified_keeps_every_identity():
    """개체 안에서만 트랙을 재표본해야 draw 마다 평가 개체 집합이 유지된다.

    평평하게 재표본하면 트랙이 적은 개체가 통째로 빠진다 — test split 에서 white 는
    트랙 2개뿐이라 200회 중 28회 draw 에서 사라졌고 그만큼 구간이 부풀었다.
    """
    groups = {"lulu": [[0, 1], [2, 3], [4], [5], [6], [7], [8], [9]],
              "white": [[10, 11]]}
    rng = np.random.default_rng(0)

    for _ in range(50):
        idx = set(build_stratified(groups, rng).tolist())
        assert idx & {10, 11}, "트랙이 적은 개체가 draw 에서 빠졌다"
        assert idx & set(range(10))


def test_resample_stratified_is_with_replacement():
    groups = {"a": [[0], [1], [2]]}
    rng = np.random.default_rng(1)
    seen = {tuple(sorted(build_stratified(groups, rng).tolist())) for _ in range(30)}
    assert len(seen) > 1, "복원추출이면 draw 마다 구성이 달라져야 한다"
    assert all(len(t) == 3 for t in seen)


def test_bootstrap_keeps_identity_count_fixed(tmp_path):
    """부트스트랩 구간은 개체 집합을 고정한 채 계산되어야 한다."""
    rows = _rows([("a", i, t, "lulu") for t in range(1, 9) for i in range(6)] +
                 [("b", i, 99, "momo") for i in range(40)])
    bench = _make(tmp_path, rows,
                  [{"file": "l.png", "label": "lulu"}, {"file": "m.png", "label": "momo"}])
    q = np.vstack([np.array([_unit([1, 0])] * 48, dtype=np.float32),
                   np.array([_unit([0, 1])] * 40, dtype=np.float32)])
    g = np.array([_unit([1, 0]), _unit([0, 1])], dtype=np.float32)

    res = evaluate(bench, q, g, bench.gallery_labels, far=0.01, min_samples=10,
                   bootstrap=100, seed=0)

    assert res["deploy_n_ids"] == 2
    assert "deploy_tar_far1_ci" in res
