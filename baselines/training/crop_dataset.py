"""학습 데이터셋을 배포와 같은 방식으로 크롭해 둔다.

왜 필요한가
-----------
`CatDataset` 은 원본 사진을 그대로 384x384 로 리사이즈한다. 그런데 학습 데이터는
3000~4000px 짜리 스마트폰 사진이라 고양이가 화면의 일부만 차지하는 반면, 배포에서는
YOLO 가 잘라낸 타이트한 크롭이 들어온다. 학습과 추론의 입력 분포가 서로 다르다.

이 스크립트는 학습 전에 한 번만 돌려 크롭본을 만들어 둔다. 학습 루프와 분리된 별도
패스이므로 YOLO 와 학습 모델이 동시에 메모리에 올라가지 않는다. 매 epoch 마다 4000px
JPEG 을 디코딩하지 않게 되어 학습도 빨라진다.

검출 실패·다중 검출 처리
------------------------
- 미검출: conf 를 낮춰 재시도 -> 그래도 없으면 기록만 남기고 건너뛴다
- 다중 검출: 면적이 압도적인 박스가 있으면 채택. 아니면 개체 프로토타입(단일 검출
  이미지들의 평균 임베딩)에 가장 가까운 박스를 고른다. 폴더명으로 정답 개체를 이미
  알고 있으므로 수동 라벨링 없이 해결된다.

사용
----
    python baselines/training/crop_dataset.py \
        --src datasets/cat_individuals_dataset \
        --dst datasets/cat_individuals_cropped

    # 크롭 없이 통계만 (수동 작업 규모 파악용)
    python baselines/training/crop_dataset.py --src ... --dst ... --report-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
DOMINANT_AREA_RATIO = 2.0   # 2위 박스보다 이만큼 크면 주피사체로 본다


@dataclass
class Detection:
    """검출 박스 하나. lumipet.core.types.BBox 없이도 쓸 수 있게 최소 필드만 둔다."""
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


# --------------------------------------------------------------------------
# 순수 함수 — 검출기 없이 단위 테스트할 수 있는 부분
# --------------------------------------------------------------------------

def select_box(
    boxes: Sequence[Detection],
    prototype: Optional[np.ndarray] = None,
    candidate_embeddings: Optional[np.ndarray] = None,
) -> Tuple[Optional[int], str]:
    """어떤 박스를 쓸지 고르고, 고른 이유를 함께 돌려준다.

    Returns:
        (선택한 인덱스 또는 None, 판정 사유)
    """
    if not boxes:
        return None, "no_detection"
    if len(boxes) == 1:
        return 0, "single"

    order = sorted(range(len(boxes)), key=lambda i: -boxes[i].area)
    top, second = boxes[order[0]], boxes[order[1]]
    if second.area <= 0 or top.area >= second.area * DOMINANT_AREA_RATIO:
        return order[0], "dominant_area"

    if prototype is not None and candidate_embeddings is not None and len(candidate_embeddings):
        sims = candidate_embeddings @ prototype
        return int(np.argmax(sims)), "prototype"

    return None, "ambiguous"


def expand_box(box: Detection, margin: float, width: int, height: int) -> Tuple[int, int, int, int]:
    """박스를 margin 배로 넓혀 이미지 경계 안으로 자른다.

    margin=1.0 이면 배포와 같은 타이트 크롭. 1.3 처럼 여유를 두면 학습 시 무작위
    서브크롭으로 검출기 지터를 흉내낼 수 있다.
    """
    cx, cy = (box.x1 + box.x2) / 2.0, (box.y1 + box.y2) / 2.0
    w, h = (box.x2 - box.x1) * margin, (box.y2 - box.y1) * margin
    x1 = int(max(0, round(cx - w / 2.0)))
    y1 = int(max(0, round(cy - h / 2.0)))
    x2 = int(min(width, round(cx + w / 2.0)))
    y2 = int(min(height, round(cy + h / 2.0)))
    return x1, y1, x2, y2


def output_path(src_path: Path, src_root: Path, dst_root: Path) -> Path:
    """원본의 폴더 구조를 그대로 유지한 출력 경로. 확장자는 .jpg 로 통일한다."""
    rel = src_path.relative_to(src_root)
    return (dst_root / rel).with_suffix(".jpg")


def area_ratio(box: Detection, width: int, height: int) -> float:
    """고양이가 원본 화면에서 차지하는 면적 비율. 크롭 효과의 크기를 가늠한다."""
    total = float(width * height)
    return box.area / total if total > 0 else 0.0


def identities_below_minimum(counts: Dict[str, int], minimum: int,
                             all_labels: Optional[Sequence[str]] = None) -> List[str]:
    """크롭 후 장수가 모자라 학습에서 빠지게 될 개체.

    all_labels 를 주면 크롭이 **한 장도** 성공하지 못한 개체까지 포함한다. 성공 집계만
    보면 그런 개체는 키 자체가 없어 검사를 빠져나간다 — 실제로 0174(20장 전부 고양이
    2마리 동시 등장)가 전량 실패했는데 보고에서 누락됐다.
    """
    labels = set(all_labels) if all_labels is not None else set(counts)
    return sorted(label for label in labels if counts.get(label, 0) < minimum)


# --------------------------------------------------------------------------
# 파이프라인
# --------------------------------------------------------------------------

def iter_images(src_root: Path) -> List[Path]:
    return sorted(
        p for p in src_root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _build_detector(cfg, classes: Sequence[int]):
    from lumipet.container import build_detector

    detector = build_detector(cfg)
    detector.cfg = cfg
    return detector


def detect(detector, image: np.ndarray, classes: Sequence[int]) -> List[Detection]:
    res = detector.predict(image)
    out = []
    for b in res.boxes:
        if classes and int(b.cls) not in classes:
            continue
        d = Detection(float(b.x1), float(b.y1), float(b.x2), float(b.y2), float(b.conf))
        if d.area > 0:
            out.append(d)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="원본 데이터셋 루트 (<루트>/<개체>/<이미지>)")
    ap.add_argument("--dst", required=True, help="크롭본을 쓸 디렉터리")
    ap.add_argument("--margin", type=float, default=1.0,
                    help="박스 확대 배율. 1.0=배포와 동일한 타이트 크롭 (기본값)")
    ap.add_argument("--conf", type=float, default=0.25, help="1차 검출 신뢰도")
    ap.add_argument("--retry-conf", type=float, default=0.10,
                    help="미검출 시 재시도할 낮은 신뢰도. 0 이면 재시도 안 함")
    ap.add_argument("--classes", default="15,16",
                    help="채택할 COCO 클래스. 15=cat, 16=dog (특이 각도의 고양이가 dog 로 잡힌다)")
    ap.add_argument("--min-images-per-id", type=int, default=4,
                    help="이 장수 미만이 되는 개체를 보고서에 표시한다")
    ap.add_argument("--resolve-multi", choices=["prototype", "largest", "skip"], default="prototype",
                    help="다중 검출 처리 방식")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--report-only", action="store_true", help="파일을 쓰지 않고 통계만 낸다")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N장만 처리 (시험용)")
    args = ap.parse_args()

    src_root, dst_root = Path(args.src), Path(args.dst)
    classes = [int(c) for c in args.classes.split(",") if c.strip() != ""]
    images = iter_images(src_root)
    if args.limit:
        images = images[:args.limit]
    if not images:
        print(f"이미지를 찾지 못했다: {src_root}")
        return 1
    print(f"대상 {len(images)}장  ({len({p.parent.name for p in images})}개체)")

    from lumipet.core.config import get_config

    cfg = get_config()
    cfg.show = cfg.save = cfg.dev = False
    cfg.conf = args.conf
    detector = _build_detector(cfg, classes)

    # ---------- 1차 패스: 검출 ----------
    records: List[dict] = []
    reasons: Counter = Counter()
    ratios: List[float] = []
    multi_pending: List[int] = []

    for i, path in enumerate(images):
        image = cv2.imread(str(path))
        if image is None:
            reasons["read_fail"] += 1
            records.append({"src": str(path), "label": path.parent.name, "reason": "read_fail"})
            continue
        h, w = image.shape[:2]

        cfg.conf = args.conf
        boxes = detect(detector, image, classes)
        retried = False
        if not boxes and args.retry_conf > 0:
            cfg.conf = args.retry_conf
            boxes = detect(detector, image, classes)
            retried = bool(boxes)

        idx, reason = select_box(boxes)
        if reason == "ambiguous" and args.resolve_multi == "largest":
            idx = max(range(len(boxes)), key=lambda j: boxes[j].area)
            reason = "largest"
        if retried and idx is not None:
            reason = f"{reason}+retry"

        rec = {
            "src": str(path), "label": path.parent.name, "reason": reason,
            "n_boxes": len(boxes), "W": w, "H": h,
            "boxes": [[b.x1, b.y1, b.x2, b.y2, b.conf] for b in boxes],
            "chosen": idx,
        }
        if idx is not None:
            rec["area_ratio"] = area_ratio(boxes[idx], w, h)
            ratios.append(rec["area_ratio"])
        elif reason == "ambiguous":
            multi_pending.append(len(records))
        records.append(rec)
        reasons[reason] += 1

        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(images)}  {dict(reasons)}", flush=True)

    # ---------- 2차 패스: 프로토타입으로 다중 검출 해소 ----------
    if multi_pending and args.resolve_multi == "prototype":
        print(f"\n다중 검출 {len(multi_pending)}장을 개체 프로토타입으로 해소한다")
        resolved = _resolve_with_prototypes(records, multi_pending, cfg, args, classes)
        reasons["ambiguous"] -= resolved
        reasons["prototype"] += resolved
        for r in records:
            if r.get("chosen") is not None and "area_ratio" not in r:
                b = Detection(*r["boxes"][r["chosen"]])
                r["area_ratio"] = area_ratio(b, r["W"], r["H"])
                ratios.append(r["area_ratio"])

    # ---------- 쓰기 ----------
    per_label: Counter = Counter()
    written = 0
    if not args.report_only:
        dst_root.mkdir(parents=True, exist_ok=True)
        for r in records:
            if r.get("chosen") is None:
                continue
            image = cv2.imread(r["src"])
            if image is None:
                continue
            b = Detection(*r["boxes"][r["chosen"]])
            x1, y1, x2, y2 = expand_box(b, args.margin, r["W"], r["H"])
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                r["reason"] = "empty_crop"
                continue
            out = output_path(Path(r["src"]), src_root, dst_root)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), crop, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
            r["dst"] = str(out)
            r["crop_w"], r["crop_h"] = x2 - x1, y2 - y1
            per_label[r["label"]] += 1
            written += 1
        manifest = dst_root / "manifest.jsonl"
        manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records))
        print(f"\n크롭 {written}장 저장 -> {dst_root}   매니페스트: {manifest}")
    else:
        for r in records:
            if r.get("chosen") is not None:
                per_label[r["label"]] += 1

    _report(records, reasons, ratios, per_label, args)
    return 0


def _resolve_with_prototypes(records, pending, cfg, args, classes) -> int:
    """단일 검출 이미지로 개체 프로토타입을 만든 뒤, 모호한 이미지의 박스를 고른다."""
    from lumipet.container import build_extractor

    by_label: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        if r.get("chosen") is not None:
            by_label[r["label"]].append(r)

    pending_labels = {records[i]["label"] for i in pending}
    cfg.db_path = str(Path(args.dst).parent / "_crop_dataset_tmp.db")
    extractor = build_extractor(cfg)

    def embed(crops: List[np.ndarray]) -> np.ndarray:
        embs = extractor.predict_batch(crops)
        embs = np.asarray(embs, dtype=np.float32)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        return embs / np.maximum(norms, 1e-9)

    prototypes: Dict[str, np.ndarray] = {}
    for label in sorted(pending_labels):
        samples = by_label.get(label, [])[:12]
        crops = []
        for r in samples:
            image = cv2.imread(r["src"])
            if image is None:
                continue
            b = Detection(*r["boxes"][r["chosen"]])
            x1, y1, x2, y2 = expand_box(b, 1.0, r["W"], r["H"])
            crop = image[y1:y2, x1:x2]
            if crop.size:
                crops.append(crop)
        if not crops:
            continue
        proto = embed(crops).mean(axis=0)
        prototypes[label] = proto / max(np.linalg.norm(proto), 1e-9)

    resolved = 0
    for i in pending:
        r = records[i]
        proto = prototypes.get(r["label"])
        if proto is None:
            continue
        image = cv2.imread(r["src"])
        if image is None:
            continue
        boxes = [Detection(*b) for b in r["boxes"]]
        crops = []
        for b in boxes:
            x1, y1, x2, y2 = expand_box(b, 1.0, r["W"], r["H"])
            c = image[y1:y2, x1:x2]
            crops.append(c if c.size else np.zeros((8, 8, 3), np.uint8))
        idx, reason = select_box(boxes, prototype=proto, candidate_embeddings=embed(crops))
        if idx is not None:
            r["chosen"], r["reason"] = idx, reason
            resolved += 1

    tmp_db = Path(cfg.db_path)
    extractor.store.close()
    if tmp_db.exists():
        tmp_db.unlink()
    return resolved


def _report(records, reasons, ratios, per_label, args) -> None:
    total = len(records)
    print("\n" + "=" * 70)
    print("검출 결과")
    print("=" * 70)
    for reason, n in reasons.most_common():
        print(f"  {reason:<20} {n:6d}  ({100.0 * n / total:5.1f}%)")
    failed = [r for r in records if r.get("chosen") is None]
    print(f"  {'-'*20} {'-'*6}")
    print(f"  {'크롭 성공':<20} {total - len(failed):6d}  ({100.0 * (total - len(failed)) / total:5.1f}%)")
    print(f"  {'수동 처리 필요':<20} {len(failed):6d}  ({100.0 * len(failed) / total:5.1f}%)")

    if ratios:
        pcts = np.percentile(ratios, [5, 25, 50, 75, 95])
        print("\n고양이가 원본에서 차지하는 면적 비율")
        print("  p5={:.1%}  p25={:.1%}  p50={:.1%}  p75={:.1%}  p95={:.1%}".format(*pcts))
        print("  (작을수록 원본 사진과 배포 크롭의 입력 분포 차이가 크다)")

    all_labels = {r["label"] for r in records}
    below = identities_below_minimum(per_label, args.min_images_per_id, all_labels)
    zero = [l for l in below if per_label.get(l, 0) == 0]
    print(f"\n크롭 후 {args.min_images_per_id}장 미만이 되는 개체: {len(below)}개"
          f"  (그중 크롭 전량 실패: {len(zero)}개)")
    if below:
        print("  " + ", ".join(below[:20]) + (" ..." if len(below) > 20 else ""))

    if failed:
        print("\n수동 처리 대상 예시 (최대 15개):")
        for r in failed[:15]:
            print(f"  [{r['reason']}] {r['src']}")


if __name__ == "__main__":
    raise SystemExit(main())
