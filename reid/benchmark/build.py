"""배포 벤치마크 자산 빌더.

3단계로 나눈다.
  gallery  : 등록 사진을 순수 검출로 크롭 -> gallery.jsonl
  montage  : 영상별 트랙 대표 크롭 몽타주 + labels_template.json
  build    : 사람이 채운 labels.json 을 적용해 크롭·manifest 생성

몽타주 단계를 따로 두는 이유: 어느 트랙이 어느 개체인지는 사람만 판정할 수 있고,
트래커가 도중에 다른 개체로 넘어가는 ID drift 도 눈으로 봐야 잡힌다.

사용:
    python -m reid.benchmark.build --stage gallery --out datasets/reid_bench/gallery
    python -m reid.benchmark.build --stage montage --videos lulu_01,lulu_02,lulu_04,lulu_05 \
        --out datasets/reid_bench/val --stride 6
    # 사람이 datasets/reid_bench/val/labels.json 편집
    python -m reid.benchmark.build --stage build --videos lulu_01,lulu_02,lulu_04,lulu_05 \
        --out datasets/reid_bench/val --stride 6
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MIN_DETECTIONS = 5


def representative_frames(frames: Sequence[int], n: int = 3) -> List[int]:
    """트랙의 처음·중간·끝 프레임. ID drift 확인용이라 시간축으로 벌려 뽑는다."""
    ordered = sorted(set(int(f) for f in frames))
    if len(ordered) <= n:
        return ordered
    idx = [round(i * (len(ordered) - 1) / (n - 1)) for i in range(n)]
    return [ordered[i] for i in sorted(set(idx))]


def eligible_tracks(counts: Dict[int, int], min_detections: int = MIN_DETECTIONS) -> List[int]:
    """검출 수가 모자란 잡음 트랙은 판정 대상에서 뺀다."""
    return sorted(t for t, n in counts.items() if n >= min_detections)


def label_template(tracks: Dict[str, Iterable[int]]) -> Dict[str, Dict[str, str]]:
    """사람이 채울 라벨 틀. 값이 빈 문자열이면 아직 판정하지 않은 것이다."""
    return {video: {str(t): "" for t in sorted(ids)} for video, ids in tracks.items()}


def validate_labels(labels: Dict[str, Dict[str, str]]) -> None:
    """빈 라벨이 남아 있으면 멈춘다.

    그대로 진행하면 해당 트랙이 조용히 빠져 검증 세트가 의도와 달라진다.
    """
    blank = [f"{video}/{track}" for video, tracks in labels.items()
             for track, value in tracks.items() if not str(value).strip()]
    if blank:
        raise ValueError(f"라벨이 비어 있는 트랙이 있다: {', '.join(sorted(blank))}")


def stride_for_fps(fps: float, hz: float) -> int:
    """목표 샘플링 주기(Hz)를 그 영상의 fps 로 환산한 프레임 간격.

    영상마다 fps 가 다르면 같은 stride 가 서로 다른 시간 간격이 된다. 60fps 영상을
    30fps 기준 stride 로 뽑으면 크롭이 2배로 나오고, 트랙 누적 창이 덮는 실제 시간도
    절반이 되어 배포 조건과 어긋난다.
    """
    if fps <= 0 or hz <= 0:
        return 1
    return max(1, int(round(fps / hz)))


def detect_scene_cuts(video_path, sigma: float = 6.0) -> List[int]:
    """편집으로 화면이 갈아치워지는 프레임 번호.

    연속 촬영이 아니라 편집된 영상이라 화면이 순식간에 바뀌는 지점이 있다. 그 지점에서
    추적기가 ID 를 그대로 이어버리면 한 트랙 안에 서로 다른 개체가 섞인다.

    64x64 회색조로 줄인 뒤 인접 프레임 평균 절대차를 보고, 평균 + sigma x 표준편차를
    넘는 지점을 전환으로 본다. 하드컷은 이 값이 압도적으로 튀어 임계값에 둔감하다.
    부드러운 디졸브는 잡히지 않는다 — 그건 추적기 ID 교환과 구분되지 않으므로
    자동 처리 대상이 아니다.
    """
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    prev, diffs = None, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(frame, (64, 64)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        diffs.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    cap.release()

    if len(diffs) < 3:
        return []
    d = np.asarray(diffs)
    if d.std() < 1e-6:
        return []
    return [int(i) for i in np.where(d > d.mean() + sigma * d.std())[0]]


def build_segment_map(frames_by_track: Dict[int, Sequence[int]],
                      cuts: Sequence[int]) -> Dict[int, List[Tuple[int, int]]]:
    """전환을 가로지르는 트랙만 구간으로 쪼갠 매핑.

    Returns:
        track_id -> [(구간 시작 프레임, 그 구간에 줄 track_id), ...] (시작 프레임 오름차순)

    가로지르지 않는 트랙은 결과에 넣지 않는다. ID 가 그대로 유지되어야 이미 판정한
    라벨이 살아남는다. 첫 구간은 원래 ID 를 쓰고, 이후 구간에만 새 ID 를 준다.
    """
    cuts = sorted(int(c) for c in cuts)
    if not frames_by_track:
        return {}
    next_id = max(int(t) for t in frames_by_track) + 1

    out: Dict[int, List[Tuple[int, int]]] = {}
    for track_id in sorted(frames_by_track):
        frames = sorted(int(f) for f in frames_by_track[track_id])
        if not frames:
            continue
        inside = [c for c in cuts if frames[0] < c <= frames[-1]]
        if not inside:
            continue
        spans = [(frames[0], int(track_id))]
        for c in inside:
            spans.append((c, next_id))
            next_id += 1
        out[int(track_id)] = spans
    return out


def remap_track(segment_map: Dict[int, List[Tuple[int, int]]],
                track_id: int, frame: int) -> int:
    """이 프레임이 속한 구간의 track_id. 쪼개지지 않은 트랙은 그대로 통과."""
    spans = segment_map.get(int(track_id))
    if not spans:
        return int(track_id)
    result = spans[0][1]
    for start, new_id in spans:
        if frame >= start:
            result = new_id
        else:
            break
    return result


def covered_fraction(box: Tuple[int, int, int, int],
                     others: Sequence[Tuple[int, int, int, int]]) -> float:
    """다른 검출 박스가 이 크롭을 얼마나 덮는지 (0~1, 최대값).

    한 크롭에 다른 개체가 함께 잡히면 그 크롭은 어느 쪽으로도 쓸 수 없다.
    genuine 으로 쓰면 정답이 흐려지고, impostor 로 쓰면 실제로 들어 있는 개체를
    오탐으로 세게 된다.
    """
    x1, y1, x2, y2 = box
    area = max(0, x2 - x1) * max(0, y2 - y1)
    if area <= 0:
        return 0.0
    best = 0.0
    for ox1, oy1, ox2, oy2 in others:
        iw = min(x2, ox2) - max(x1, ox1)
        ih = min(y2, oy2) - max(y1, oy1)
        if iw <= 0 or ih <= 0:
            continue
        best = max(best, (iw * ih) / area)
    return float(best)


def contaminated_rate(ratios: Sequence[float], threshold: float = 0.25) -> float:
    """혼입된 프레임의 비율. 스치듯 겹친 한두 프레임과 지속적 혼입을 구분한다."""
    ratios = list(ratios)
    if not ratios:
        return 0.0
    return sum(1 for r in ratios if r > threshold) / len(ratios)


def check_video_exists(video_path) -> None:
    """cv2.VideoCapture 는 없는 경로에도 예외를 내지 않는다.

    그대로 두면 오타 하나로 그 영상이 0 크롭이 되고, 벤치마크가 조용히 잘린 채
    정상 종료한다.
    """
    if not Path(video_path).is_file():
        raise FileNotFoundError(f"영상을 찾을 수 없다: {video_path}")


def check_gallery_coverage(source_labels: Sequence[str],
                           gallery_counts: Dict[str, int]) -> None:
    """등록 폴더에 있는 개체가 갤러리에 모두 들어갔는지 확인한다.

    운영 등록에는 Tier-2 fallback 이 있어(models/extractor/model.py) 전부 게이트를
    탈락해도 최대 3장을 구제한다. 여기에는 그 구제가 없으므로, 게이트를 전부 탈락한
    개체는 갤러리에서 사라지고 평가에서도 조용히 빠진다 — 운영에는 등록된 고양이인데.
    """
    missing = sorted(set(source_labels) - {k for k, n in gallery_counts.items() if n > 0})
    if missing:
        raise ValueError(
            f"갤러리에 크롭이 하나도 없는 개체: {', '.join(missing)}. "
            f"등록 품질 게이트를 전부 탈락했다. --no-quality-gate 로 다시 만들거나 "
            f"등록 사진을 보강할 것."
        )


def check_label_coverage(video: str, labels: Dict[str, str],
                         track_counts: Dict[int, int],
                         min_detections: int = MIN_DETECTIONS) -> None:
    """라벨 파일이 실제로 등장한 트랙을 모두 덮는지 확인한다.

    덮지 않으면 그 트랙의 크롭이 아무 경고 없이 버려진다. 몽타주를 만든 뒤 스캔을
    다시 하면 트랙 구성이 달라질 수 있어서 실제로 일어난다.
    검출 수가 min_detections 미만인 잡음 트랙은 판정 대상이 아니므로 제외한다.
    """
    missing = sorted(t for t, n in track_counts.items()
                     if n >= min_detections and str(t) not in labels)
    if missing:
        raise ValueError(
            f"{video}: 라벨이 없는 트랙이 있다 — "
            f"{', '.join('t' + str(t) for t in missing)}. "
            f"labels.json 을 최신 labels_template.json 기준으로 갱신할 것."
        )


def manifest_record(video: str, frame: int, track_id: int, label: str,
                    bbox: Tuple[int, int, int, int], conf: float, weight: float,
                    covered: float = 0.0) -> dict:
    """manifest.jsonl 한 줄.

    weight 와 covered 는 모델과 무관하므로 크롭 시점에 확정한다. covered 를 남겨두면
    나중에 혼입 크롭을 재스캔 없이 걸러낼 수 있다.
    """
    return {
        "video": video, "frame": int(frame), "track_id": int(track_id), "label": label,
        "file": f"crops/{video}/f{int(frame):06d}_t{int(track_id):03d}.png",
        "bbox": [int(v) for v in bbox], "conf": float(conf), "weight": float(weight),
        "covered": float(covered),
    }


# --------------------------------------------------------------------------
# 실행부 — 검출기가 필요하다. 평가 경로가 YOLO 를 끌어오지 않도록 지연 import 한다.
# --------------------------------------------------------------------------

def _detector(cfg):
    from reid.container import build_detector

    det = build_detector(cfg)
    det.cfg = cfg
    return det


def _crop_weight(crop, imgsz: int) -> float:
    """누적 평균에 쓸 가중치. blur x 면적.

    주의: 배포(models/reid/predict.py)는 **원본 해상도**에서 Laplacian 분산을 재는데
    여기서는 imgsz 로 리사이즈한 뒤 잰다. Laplacian 분산은 해상도에 크게 의존해서
    (core/filters.laplacian_variance 의 설명 참고) 두 값은 서로 다르다.

    리사이즈 쪽이 맞다고 보고 여기서는 그대로 둔다 — 배포의 원본 해상도 계산은
    핸드오프에 이미 고쳐야 할 항목으로 올라 있다. 배포가 바뀌면 여기와 일치하게 된다.
    그때까지 벤치마크의 누적 가중치는 배포와 완전히 같지 않다.
    """
    from reid.core.filters import laplacian_variance

    return max(1e-3, laplacian_variance(crop, imgsz=imgsz) * crop.shape[0] * crop.shape[1])


def _scan_video(det, video_path, stride: int, split_cuts: bool = True,
                sample_hz: Optional[float] = None):
    """추적을 켠 채 전 프레임을 검출하고 stride 간격의 크롭만 모은다.

    프레임을 건너뛰며 추적하면 track_id 가 달라지므로 검출은 모든 프레임에 대해 한다.

    split_cuts 면 화면 전환을 가로지르는 트랙을 구간별로 쪼갠다. 편집 영상에서
    추적기가 전환을 넘어 ID 를 이어버리면 한 트랙에 서로 다른 개체가 섞인다.
    """
    import cv2

    pred = det._get_predictor()
    det.predictor = pred
    pred.streaming = True
    det.model.predictor = None      # 영상 간 추적 상태 초기화

    check_video_exists(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if sample_hz:
        stride = stride_for_fps(cap.get(cv2.CAP_PROP_FPS), sample_hz)
        print(f"  {Path(video_path).stem}: fps={cap.get(cv2.CAP_PROP_FPS):.0f} -> stride {stride}")
    frames, fi = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pred.predict_once(frame)
        if fi % stride == 0:
            all_boxes = [(int(b.x1), int(b.y1), int(b.x2), int(b.y2)) for b in res.boxes]
            for i, b in enumerate(res.boxes):
                if b.track_id is None:
                    continue
                crop = b.crop(res.orig_img)
                if crop.size == 0 or min(crop.shape[:2]) < 32:
                    continue
                box = all_boxes[i]
                covered = covered_fraction(box, all_boxes[:i] + all_boxes[i + 1:])
                frames.append((fi, int(b.track_id), box, float(b.conf),
                               crop.copy(), covered))
        fi += 1
    cap.release()

    if not split_cuts or not frames:
        return frames

    cuts = detect_scene_cuts(video_path)
    if not cuts:
        return frames
    by_track: Dict[int, List[int]] = {}
    for f, tid, *_ in frames:
        by_track.setdefault(tid, []).append(f)
    seg = build_segment_map(by_track, cuts)
    if not seg:
        return frames
    print(f"  화면 전환 {len(cuts)}개 -> 트랙 {len(seg)}개를 구간으로 분리")
    return [(f, remap_track(seg, tid, f), bbox, conf, crop, cov)
            for f, tid, bbox, conf, crop, cov in frames]


def _stage_gallery(cfg, out_dir, args) -> int:
    """등록 사진을 운영과 같은 조건으로 크롭한다.

    등록 품질 게이트를 그대로 적용하는 이유: 게이트에서 탈락한 사진은 운영 갤러리에
    없다. 그런 사진을 벤치마크 갤러리에 넣으면 배포보다 유리한 조건에서 재게 되어
    벤치마크가 낙관 편향된다.
    """
    import json
    import cv2

    from reid.core.quality import RegistrationQualityInspector

    det = _detector(cfg)
    inspector = RegistrationQualityInspector(
        min_blur=getattr(cfg, "reg_blur_threshold", 30.0),
        min_size=getattr(cfg, "reg_min_crop_size", 64),
        min_conf=getattr(cfg, "reg_min_det_conf", 0.60),
        adaptive_blur_size=getattr(cfg, "reg_adaptive_blur_size", 512),
        adaptive_min_blur=getattr(cfg, "reg_adaptive_min_blur", 5.0),
        blur_imgsz=getattr(cfg, "imgsz", 384),
    )

    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    rows, rejected = [], 0
    root = Path(args.registration_root)
    for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for img_path in sorted(label_dir.iterdir()):
            if img_path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            im = cv2.imread(str(img_path))
            if im is None:
                continue
            res = det.predict(im)            # streaming=False -> 순수 검출
            if len(res.boxes) != 1:
                print(f"  건너뜀 {img_path.name} (박스 {len(res.boxes)}개)")
                rejected += 1
                continue
            box = res.boxes[0]
            crop = box.crop(res.orig_img)
            if args.apply_quality_gate:
                qm = inspector.inspect_single_crop(crop, det_conf=float(box.conf),
                                                   image_name=img_path.name)
                if not qm.is_valid:
                    print(f"  게이트 탈락 {img_path.name} "
                          f"({qm.crop_w}x{qm.crop_h}, blur={qm.blur_score:.1f}, "
                          f"conf={qm.det_conf:.2f})")
                    rejected += 1
                    continue
            name = f"{label_dir.name}__{img_path.stem}.png"
            cv2.imwrite(str(crops_dir / name), crop)
            rows.append({"file": f"crops/{name}", "label": label_dir.name})
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    check_gallery_coverage([p.name for p in root.iterdir() if p.is_dir()], counts)
    (out_dir / "gallery.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"갤러리 {len(rows)}장 채택, {rejected}장 제외 -> {out_dir}")
    return 0


def _stage_montage(cfg, out_dir, args) -> int:
    import collections
    import json
    import cv2
    import numpy as np

    det = _detector(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_by_video = {}
    CELL = 170
    for video in args.videos.split(","):
        video = video.strip()
        found = _scan_video(det, Path(args.video_root) / f"{video}.mp4",
                            args.stride, split_cuts=args.split_cuts,
                            sample_hz=args.sample_hz)
        by_track = collections.defaultdict(list)
        for fi, tid, bbox, conf, crop, cov in found:
            by_track[tid].append((fi, crop))
        keep = eligible_tracks({t: len(v) for t, v in by_track.items()}, args.min_detections)
        tracks_by_video[video] = keep

        cells = []
        for tid in keep:
            frames = [f for f, _ in by_track[tid]]
            for f in representative_frames(frames, n=3):
                crop = dict(by_track[tid])[f]
                h, w = crop.shape[:2]
                s = CELL / max(h, w)
                r = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))))
                cell = np.full((CELL + 18, CELL, 3), 30, np.uint8)
                y0, x0 = (CELL - r.shape[0]) // 2, (CELL - r.shape[1]) // 2
                cell[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
                cv2.putText(cell, f"t{tid} f{f}", (3, CELL + 13),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                cells.append(cell)
        if cells:
            per_row = 9
            rows = [np.hstack(cells[i:i + per_row]) for i in range(0, len(cells), per_row)]
            width = max(r.shape[1] for r in rows)
            rows = [r if r.shape[1] == width else
                    np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 30, np.uint8)])
                    for r in rows]
            cv2.imwrite(str(out_dir / f"montage_{video}.png"), np.vstack(rows))
        print(f"{video}: 유효 트랙 {len(keep)}개 -> montage_{video}.png")

    tmpl = label_template(tracks_by_video)
    (out_dir / "labels_template.json").write_text(
        json.dumps(tmpl, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n라벨 틀 -> {out_dir / 'labels_template.json'}")
    print("이 파일을 labels.json 으로 복사한 뒤 트랙마다 개체명 / unknown_x / skip 을 채울 것.")
    return 0


def _stage_build(cfg, out_dir, args) -> int:
    import json
    import cv2

    labels_path = out_dir / "labels.json"
    if not labels_path.is_file():
        raise FileNotFoundError(
            f"{labels_path} 가 없다. --stage montage 로 만든 labels_template.json 을 "
            f"labels.json 으로 복사해 채울 것.")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    validate_labels(labels)

    det = _detector(cfg)
    imgsz = int(getattr(cfg, "imgsz", 384))
    records = []
    for video in args.videos.split(","):
        video = video.strip()
        vlabels = labels.get(video, {})
        (out_dir / "crops" / video).mkdir(parents=True, exist_ok=True)
        found = _scan_video(det, Path(args.video_root) / f"{video}.mp4", args.stride,
                            split_cuts=args.split_cuts, sample_hz=args.sample_hz)
        counts: Dict[int, int] = {}
        for _, tid, *_ in found:
            counts[tid] = counts.get(tid, 0) + 1
        check_label_coverage(video, vlabels, counts, args.min_detections)
        for fi, tid, bbox, conf, crop, cov in found:
            label = vlabels.get(str(tid))
            if label is None or label == "skip":
                continue
            rec = manifest_record(video, fi, tid, label, bbox, conf,
                                  _crop_weight(crop, imgsz), covered=cov)
            cv2.imwrite(str(out_dir / rec["file"]), crop)
            records.append(rec)
        print(f"{video}: {sum(1 for r in records if r['video'] == video)} crops")

    (out_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    counts = {}
    for r in records:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print(f"\n총 {len(records)} crops -> {out_dir / 'manifest.jsonl'}")
    print("라벨별 장수: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0


def _stage_inspect(cfg, out_dir, args) -> int:
    """트랙별 공간 혼입률을 보고한다. 파일은 쓰지 않는다.

    한 크롭에 다른 개체가 함께 잡힌 경우를 사람이 일일이 찾지 않아도 되게 한다.
    """
    import collections
    import json

    labels_path = out_dir / "labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.is_file() else {}

    det = _detector(cfg)
    print(f"{'video':<10}{'track':<8}{'크롭':>5}{'혼입률':>8}{'평균겹침':>9}  라벨")
    flagged = []
    for video in args.videos.split(","):
        video = video.strip()
        found = _scan_video(det, Path(args.video_root) / f"{video}.mp4",
                            args.stride, split_cuts=args.split_cuts,
                            sample_hz=args.sample_hz)
        by_track = collections.defaultdict(list)
        for _, tid, _, _, _, cov in found:
            by_track[tid].append(cov)
        for tid in sorted(by_track, key=lambda t: -contaminated_rate(by_track[t], args.overlap_threshold)):
            covs = by_track[tid]
            if len(covs) < args.min_detections:
                continue
            rate = contaminated_rate(covs, args.overlap_threshold)
            lab = labels.get(video, {}).get(str(tid), "?")
            mark = "  <-- 검토" if rate >= args.contamination_report else ""
            if rate >= args.contamination_report and lab != "skip":
                flagged.append((video, tid, rate, lab))
            print(f"{video:<10}t{tid:<7}{len(covs):>5}{rate * 100:>7.0f}%"
                  f"{sum(covs) / len(covs):>9.2f}  {lab}{mark}")

    print()
    if flagged:
        print(f"검토 권장 {len(flagged)}개 (혼입률 {args.contamination_report * 100:.0f}% 이상, skip 아님):")
        for v, t, r, lab in flagged:
            print(f"  {v}/t{t}  혼입 {r * 100:.0f}%  현재 라벨 '{lab}'")
    else:
        print("혼입률이 높은 트랙 없음.")
    return 0


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True,
                    choices=["gallery", "montage", "build", "inspect"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--videos", default="", help="쉼표로 구분한 영상 이름 (확장자 제외)")
    ap.add_argument("--video-root", default="datasets/cream_heroes")
    ap.add_argument("--registration-root", default="datasets/cream_heroes")
    ap.add_argument("--stride", type=int, default=6,
                    help="프레임 간격. --sample-hz 를 주면 무시된다")
    ap.add_argument("--sample-hz", type=float, default=None,
                    help="초당 샘플 수. 영상마다 fps 가 다를 때 시간 간격을 맞춘다")
    ap.add_argument("--min-detections", type=int, default=MIN_DETECTIONS)
    ap.add_argument("--overlap-threshold", type=float, default=0.25,
                    help="크롭이 이만큼 덮이면 그 프레임을 혼입으로 본다")
    ap.add_argument("--contamination-report", type=float, default=0.3,
                    help="혼입 프레임 비율이 이 이상인 트랙을 검토 대상으로 표시한다")
    ap.add_argument("--no-split-cuts", dest="split_cuts", action="store_false",
                    help="화면 전환에서 트랙을 쪼개지 않는다 (기본은 쪼갠다)")
    ap.add_argument("--no-quality-gate", dest="apply_quality_gate",
                    action="store_false",
                    help="등록 품질 게이트를 적용하지 않는다 (기본은 적용)")
    args = ap.parse_args()

    from reid.core.config import get_config

    cfg = get_config()
    cfg.show = cfg.save = cfg.dev = False
    out_dir = Path(args.out)

    if args.stage in ("montage", "build", "inspect") and not args.videos.strip():
        ap.error(f"--stage {args.stage} 에는 --videos 가 필요하다")

    if args.stage == "gallery":
        return _stage_gallery(cfg, out_dir, args)
    if args.stage == "montage":
        return _stage_montage(cfg, out_dir, args)
    if args.stage == "inspect":
        return _stage_inspect(cfg, out_dir, args)
    return _stage_build(cfg, out_dir, args)


if __name__ == "__main__":
    raise SystemExit(main())
