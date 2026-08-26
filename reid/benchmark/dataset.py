import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

UNKNOWN_PREFIX = "unknown"
SKIP_LABEL = "skip"


@dataclass(frozen=True)
class BenchmarkItem:
    """크롭 1건. track_id/frame 은 배포와 같은 누적 평균을 재현하는 데 쓴다."""
    video: str
    frame: int
    track_id: int
    label: str
    path: Path
    weight: float
    covered: float = 0.0   # 다른 검출 박스가 이 크롭을 덮은 최대 비율


class BenchmarkSet:
    """한 split(val 또는 test)의 크롭 목록과 갤러리.

    갤러리는 split 들이 공유하므로 기본 위치를 split 의 형제 디렉터리로 둔다.
    """

    def __init__(self, items: List[BenchmarkItem],
                 gallery: List[Tuple[Path, str]], root: Path) -> None:
        self.items = items
        self.root = root
        self._gallery = gallery

    @classmethod
    def load(cls, split_dir: Union[str, Path],
             gallery_dir: Optional[Union[str, Path]] = None,
             max_covered: Optional[float] = None) -> "BenchmarkSet":
        """검증 세트를 읽는다.

        max_covered 를 주면 다른 개체가 그만큼 넘게 덮은 크롭을 뺀다. 그런 크롭은
        genuine 으로 쓰면 정답이 흐려지고 impostor 로 쓰면 실제로 들어 있는 개체를
        오탐으로 세게 된다. 트랙 전체를 버리는 것보다 크롭만 빼는 편이 표본을 아낀다.
        """
        split_dir = Path(split_dir)
        manifest = split_dir / "manifest.jsonl"
        if not manifest.is_file():
            raise FileNotFoundError(f"벤치마크 manifest 가 없다: {manifest}")

        items: List[BenchmarkItem] = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["label"] == SKIP_LABEL:
                continue
            covered = float(r.get("covered", 0.0))
            if max_covered is not None and covered > max_covered:
                continue
            items.append(BenchmarkItem(
                video=r["video"], frame=int(r["frame"]), track_id=int(r["track_id"]),
                label=r["label"], path=split_dir / r["file"], weight=float(r["weight"]),
                covered=covered,
            ))

        gdir = Path(gallery_dir) if gallery_dir is not None else split_dir.parent / "gallery"
        gfile = gdir / "gallery.jsonl"
        if not gfile.is_file():
            raise FileNotFoundError(f"갤러리 manifest 가 없다: {gfile}")
        gallery = []
        for line in gfile.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            gallery.append((gdir / r["file"], r["label"]))

        return cls(items, gallery, split_dir)

    # -- 조회 ---------------------------------------------------------
    @property
    def paths(self) -> List[str]:
        return [str(it.path) for it in self.items]

    @property
    def labels(self) -> np.ndarray:
        return np.array([it.label for it in self.items])

    @property
    def weights(self) -> np.ndarray:
        return np.array([it.weight for it in self.items], dtype=np.float64)

    @property
    def gallery_paths(self) -> List[str]:
        return [str(p) for p, _ in self._gallery]

    @property
    def gallery_labels(self) -> np.ndarray:
        return np.array([lab for _, lab in self._gallery])

    @property
    def has_unknown(self) -> bool:
        """미등록 개체 표본이 실제로 있는가. impostor 구성 방식을 가른다."""
        return any(it.label.startswith(UNKNOWN_PREFIX) for it in self.items)

    # -- 누적 평균 ----------------------------------------------------
    def _track_groups(self) -> Dict[Tuple[str, int], List[int]]:
        """(video, track_id) 별 인덱스를 프레임 순으로 모은다."""
        groups: Dict[Tuple[str, int], List[int]] = {}
        for i, it in enumerate(self.items):
            groups.setdefault((it.video, it.track_id), []).append(i)
        for key, idx in groups.items():
            groups[key] = sorted(idx, key=lambda i: self.items[i].frame)
        return groups

    @property
    def track_indices(self) -> List[List[int]]:
        """트랙별 인덱스 목록. 부트스트랩이 트랙 단위로 재표본할 때 쓴다."""
        return list(self._track_groups().values())

    def accumulate(self, emb: np.ndarray, window: int) -> np.ndarray:
        """트랙별 최근 window 개의 가중평균. 트랙 경계를 넘지 않는다.

        배포(core/tracker.py TrackState)와 **완전히 같지는 않다.** 배포는 관측을 10개로
        제한하되 마지막 3개를 FIFO 로 지키고 나머지 7개 중 유사도가 가장 낮은 것을
        밀어내며, 새 관측이 그 최솟값을 못 넘으면 아예 버린다. 또 should_match 주기에
        걸릴 때만 재추출한다. 즉 트랙이 10 크롭을 넘으면 두 방식의 질의 임베딩이 갈린다.

        여기서 단순 이동평균을 쓰는 이유는 배포의 축출 규칙이 매칭 결과(유사도)에
        의존해 되먹임 구조를 이루기 때문이다. 재현하려면 상태 머신 임계값까지 함께
        가져와야 하고, 그러면 벤치마크가 그 설정에 묶인다. 정확한 재현은 별도 작업으로 둔다.
        """
        emb = np.asarray(emb, dtype=np.float32)
        w = self.weights
        out = np.zeros_like(emb)
        for idx in self._track_groups().values():
            for n, i in enumerate(idx):
                hist = idx[max(0, n + 1 - window): n + 1]
                mean = (emb[hist] * w[hist][:, None]).sum(0) / w[hist].sum()
                norm = float(np.linalg.norm(mean))
                out[i] = mean / norm if norm > 1e-6 else mean
        return out
