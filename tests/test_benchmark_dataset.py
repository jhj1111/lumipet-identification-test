"""검증 세트 로딩과 트랙 누적 평균.

배포는 트랙 단위 누적 가중평균으로 질의를 만든다. 검증도 같은 방식이어야
학습 중 지표가 배포 성능을 대변한다.
"""
import json

import numpy as np
import pytest

from reid.benchmark import BenchmarkSet


def _write(root, split, rows, gallery_rows):
    split_dir = root / split
    (split_dir / "crops").mkdir(parents=True)
    (split_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    gdir = root / "gallery"
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "gallery.jsonl").write_text(
        "\n".join(json.dumps(r) for r in gallery_rows), encoding="utf-8"
    )
    return split_dir


def _row(video, frame, track_id, label, weight=1.0):
    return {"video": video, "frame": frame, "track_id": track_id, "label": label,
            "file": f"crops/{video}/f{frame:06d}_t{track_id:03d}.png",
            "bbox": [0, 0, 10, 10], "conf": 0.9, "weight": weight}


def test_load_reads_items_and_gallery(tmp_path):
    split_dir = _write(
        tmp_path, "val",
        [_row("lulu_02", 0, 1, "lulu"), _row("lulu_02", 6, 1, "lulu")],
        [{"file": "crops/lulu_a.png", "label": "lulu"}],
    )

    bench = BenchmarkSet.load(split_dir)

    assert len(bench.items) == 2
    assert list(bench.labels) == ["lulu", "lulu"]
    assert bench.paths[0].endswith("f000000_t001.png")
    assert list(bench.gallery_labels) == ["lulu"]
    assert bench.gallery_paths[0].endswith("lulu_a.png")


def test_load_drops_skip_labels(tmp_path):
    """skip 은 판정 불가·ID drift 트랙이다. 검증 세트에 넣으면 오라벨이 된다."""
    split_dir = _write(
        tmp_path, "val",
        [_row("lulu_02", 0, 1, "lulu"), _row("lulu_02", 0, 2, "skip")],
        [{"file": "crops/lulu_a.png", "label": "lulu"}],
    )

    bench = BenchmarkSet.load(split_dir)

    assert len(bench.items) == 1
    assert list(bench.labels) == ["lulu"]


def test_has_unknown_detects_prefixed_labels(tmp_path):
    split_dir = _write(
        tmp_path, "val",
        [_row("lulu_04", 0, 1, "lulu"), _row("lulu_04", 0, 2, "unknown_a")],
        [{"file": "crops/lulu_a.png", "label": "lulu"}],
    )
    assert BenchmarkSet.load(split_dir).has_unknown is True

    split_dir2 = _write(
        tmp_path / "other", "test",
        [_row("white_01", 0, 1, "white")],
        [{"file": "crops/white_a.png", "label": "white"}],
    )
    assert BenchmarkSet.load(split_dir2).has_unknown is False


def test_accumulate_does_not_cross_track_boundaries(tmp_path):
    """트랙이 다르면 임베딩을 섞으면 안 된다. 다른 개체일 수 있다."""
    split_dir = _write(
        tmp_path, "val",
        [_row("v", 0, 1, "lulu"), _row("v", 3, 2, "momo")],
        [{"file": "crops/g.png", "label": "lulu"}],
    )
    bench = BenchmarkSet.load(split_dir)
    emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    out = bench.accumulate(emb, window=10)

    assert np.allclose(out[0], [1.0, 0.0])
    assert np.allclose(out[1], [0.0, 1.0])


def test_accumulate_uses_weights_and_window(tmp_path):
    """창 크기만큼의 최근 관측을 blur x 면적 가중으로 평균한다."""
    split_dir = _write(
        tmp_path, "val",
        [_row("v", 0, 1, "lulu", weight=1.0),
         _row("v", 3, 1, "lulu", weight=3.0),
         _row("v", 6, 1, "lulu", weight=1.0)],
        [{"file": "crops/g.png", "label": "lulu"}],
    )
    bench = BenchmarkSet.load(split_dir)
    emb = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)

    out = bench.accumulate(emb, window=2)

    # 2번째: (1*[1,0] + 3*[0,1]) / 4 = [0.25, 0.75] -> 정규화
    expected = np.array([0.25, 0.75]); expected /= np.linalg.norm(expected)
    assert np.allclose(out[1], expected, atol=1e-6)
    # 3번째: 창 2 이므로 2·3번째만. (3*[0,1] + 1*[1,0]) / 4
    expected3 = np.array([0.25, 0.75]); expected3 /= np.linalg.norm(expected3)
    assert np.allclose(out[2], expected3, atol=1e-6)


def test_accumulate_orders_by_frame_not_manifest(tmp_path):
    """manifest 순서가 뒤섞여 있어도 시간순으로 누적해야 한다."""
    split_dir = _write(
        tmp_path, "val",
        [_row("v", 6, 1, "lulu"), _row("v", 0, 1, "lulu")],
        [{"file": "crops/g.png", "label": "lulu"}],
    )
    bench = BenchmarkSet.load(split_dir)
    emb = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)

    out = bench.accumulate(emb, window=10)

    # frame 0(=index 1)이 먼저다. 그 시점의 누적은 자기 자신뿐이다.
    assert np.allclose(out[1], [1.0, 0.0])
    # frame 6(=index 0)은 둘의 평균이다.
    mixed = np.array([0.5, 0.5]); mixed /= np.linalg.norm(mixed)
    assert np.allclose(out[0], mixed, atol=1e-6)


def test_load_errors_when_manifest_missing(tmp_path):
    """조용히 빈 세트를 돌려주면 지표가 0으로 나와 원인을 못 찾는다."""
    (tmp_path / "val").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        BenchmarkSet.load(tmp_path / "val")


# --- 공간 혼입 크롭 걸러내기 ---------------------------------------------
# 한 크롭에 다른 개체가 함께 잡히면 genuine 으로도 impostor 로도 못 쓴다.
# 트랙 전체를 버리는 대신 해당 크롭만 뺀다.

def _row_cov(video, frame, track_id, label, covered):
    r = _row(video, frame, track_id, label)
    r["covered"] = covered
    return r


def test_load_drops_contaminated_crops(tmp_path):
    split_dir = _write(
        tmp_path, "val",
        [_row_cov("v", 0, 1, "lulu", 0.0),
         _row_cov("v", 6, 1, "lulu", 0.6),
         _row_cov("v", 12, 1, "lulu", 0.1)],
        [{"file": "crops/g.png", "label": "lulu"}],
    )

    bench = BenchmarkSet.load(split_dir, max_covered=0.25)

    assert [it.frame for it in bench.items] == [0, 12]


def test_load_keeps_everything_without_threshold(tmp_path):
    split_dir = _write(
        tmp_path, "val",
        [_row_cov("v", 0, 1, "lulu", 0.0), _row_cov("v", 6, 1, "lulu", 0.9)],
        [{"file": "crops/g.png", "label": "lulu"}],
    )
    assert len(BenchmarkSet.load(split_dir).items) == 2


def test_load_treats_missing_covered_as_clean(tmp_path):
    """covered 필드가 없던 시절의 manifest 도 읽혀야 한다."""
    split_dir = _write(
        tmp_path, "val",
        [_row("v", 0, 1, "lulu")],     # covered 키 없음
        [{"file": "crops/g.png", "label": "lulu"}],
    )
    bench = BenchmarkSet.load(split_dir, max_covered=0.25)
    assert len(bench.items) == 1
    assert bench.items[0].covered == 0.0
