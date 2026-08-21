from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import os

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.model_selection import train_test_split

from reid.data.sampler import PKSampler
from reid.data.transforms import get_train_transform, get_val_transform
from reid.utils.logger import LOGGER

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


class CatDataset(Dataset):
    def __init__(self, image_paths: List[str], labels: List[str], transform: Optional[Any] = None, label_to_idx: Optional[Dict[str, int]] = None) -> None:
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

        # Label mapping (str -> int)
        if label_to_idx is not None:
            self.label_to_idx = label_to_idx
        else:
            unique_labels = sorted(list(set(labels)))
            self.label_to_idx = {label: i for i, label in enumerate(unique_labels)}

        self.idx_to_label = {i: label for label, i in self.label_to_idx.items()}
        self.targets = [self.label_to_idx[l] for l in labels]

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.image_paths[idx]
        label = self.targets[idx]

        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)

        return img, label


class CatDataLoader:
    """
    Handles dataset loading, splitting, and DataLoader creation.

    여러 데이터셋 루트를 받을 수 있다. 루트가 2개 이상이면 라벨에 데이터셋
    이름을 붙여(`<루트명>/<개체명>`) 서로 다른 개체가 같은 클래스로 합쳐지는
    사고를 막는다.
    """

    def __init__(self, dataset_path: Union[str, Path, Sequence[Union[str, Path]]],
                 imgsz: int = 384, min_images_per_id: int = 4,
                 augment: str = "medium") -> None:
        if isinstance(dataset_path, (str, Path)):
            self.roots = [Path(dataset_path)]
        else:
            self.roots = [Path(p) for p in dataset_path]

        self.dataset_path = dataset_path
        self.imgsz = imgsz
        self.min_images_per_id = min_images_per_id
        self.augment = augment

        self.transform = get_val_transform(imgsz)          # 하위호환
        self.train_transform = get_train_transform(imgsz, augment)
        self.val_transform = get_val_transform(imgsz)

        self.images_by_label = self._scan()

        # 하위호환: 평탄화된 목록
        self.image_paths: List[str] = []
        self.labels: List[str] = []
        for label in sorted(self.images_by_label):
            for path in self.images_by_label[label]:
                self.image_paths.append(path)
                self.labels.append(label)

        # split() 호출 전에는 비어 있다.
        self.label_to_idx: Dict[str, int] = {}
        self.holdout_labels: List[str] = []
        self.train_items: List[Tuple[str, str]] = []
        self.val_items: List[Tuple[str, str]] = []
        self.gallery_items: List[Tuple[str, str]] = []
        self.query_items: List[Tuple[str, str]] = []
        self.query_unknown_mask: List[bool] = []
        self.stats: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def _scan(self) -> Dict[str, List[str]]:
        """개체(라벨) 단위로 이미지를 모은다.

        최소 장수 판정을 디렉터리마다 하지 않고 개체 단위로 합산한 뒤에 한다.
        세션별로 잘게 나뉜 데이터셋이 통째로 스킵되는 것을 막기 위함이다.
        """
        use_namespace = len(self.roots) > 1
        by_label: Dict[str, List[str]] = {}
        skipped = 0

        for root in self.roots:
            if not root.exists():
                LOGGER.warning(f"Dataset path {root} does not exist.")
                continue

            for name in sorted(os.listdir(root)):
                id_dir = root / name
                if not id_dir.is_dir():
                    continue

                images = sorted(
                    str(f) for f in id_dir.rglob("*")
                    if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
                )
                if len(images) < self.min_images_per_id:
                    skipped += 1
                    continue

                label = f"{root.name}/{name}" if use_namespace else name
                by_label[label] = images

        if skipped:
            LOGGER.warning(
                f"Skipped {skipped} identity(ies) with fewer than "
                f"{self.min_images_per_id} images."
            )
        return by_label

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------

    def _select_holdout(self, ratio: float) -> List[str]:
        """계통 추출로 open-set holdout 개체를 고른다.

        무작위로 뽑으면 이미지가 유난히 많은 개체가 통째로 빠져 학습 데이터를
        크게 잃는 사고가 시드 운에 좌우된다. 이미지 수로 정렬한 뒤 균등 간격으로
        뽑으면 결정적이고 분포 대표성도 있다.
        """
        if ratio <= 0:
            return []

        holdout: List[str] = []
        multi = len(self.roots) > 1
        for root in self.roots:
            prefix = f"{root.name}/" if multi else ""
            labels = [l for l in sorted(self.images_by_label) if l.startswith(prefix)]
            if not labels:
                continue

            labels.sort(key=lambda l: (len(self.images_by_label[l]), l))
            n = min(max(1, int(round(len(labels) * ratio))), len(labels))
            step = len(labels) / n
            picked = [labels[min(len(labels) - 1, int(i * step + step / 2))] for i in range(n)]
            holdout.extend(dict.fromkeys(picked))

        return sorted(set(holdout))

    def split(self, openset_ratio: float = 0.1, known_ratio: float = 0.7,
              test_size: float = 0.2) -> None:
        """holdout 선정 → 학습 라벨 확정 → train/val 분할.

        label_to_idx 는 holdout 을 제외한 학습 라벨로만 만든다. num_classes 가
        학습 개체 수와 일치해야 ArcFace W 의 열이 맞는다.
        """
        self.holdout_labels = self._select_holdout(openset_ratio)
        holdout_set = set(self.holdout_labels)

        train_labels = [l for l in sorted(self.images_by_label) if l not in holdout_set]
        if not train_labels:
            raise ValueError(
                "No identities left for training after the open-set holdout. "
                f"Lower openset_ratio (current: {openset_ratio})."
            )
        self.label_to_idx = {label: i for i, label in enumerate(train_labels)}

        # closed-set: 개체별로 이미지를 train/val 로 나눈다 (정렬 기준 결정적 분할)
        self.train_items, self.val_items = [], []
        for label in train_labels:
            images = self.images_by_label[label]
            n_val = max(1, int(round(len(images) * test_size)))
            n_val = min(n_val, len(images) - 1)
            self.val_items.extend((p, label) for p in images[:n_val])
            self.train_items.extend((p, label) for p in images[n_val:])

        # open-set: holdout 을 known / unknown 으로 나눈다
        by_count = sorted(self.holdout_labels,
                          key=lambda l: (-len(self.images_by_label[l]), l))
        n_known = min(max(1, int(round(len(by_count) * known_ratio))), len(by_count)) if by_count else 0
        known, unknown = by_count[:n_known], by_count[n_known:]

        self.gallery_items, self.query_items, self.query_unknown_mask = [], [], []
        for label in known:
            images = self.images_by_label[label]
            half = max(1, len(images) // 2)
            self.gallery_items.extend((p, label) for p in images[:half])
            for p in images[half:]:
                self.query_items.append((p, label))
                self.query_unknown_mask.append(False)
        for label in unknown:
            for p in self.images_by_label[label]:
                self.query_items.append((p, label))
                self.query_unknown_mask.append(True)

        self.stats = {
            "n_roots": len(self.roots),
            "n_ids": len(self.images_by_label),
            "n_imgs": len(self.image_paths),
            "n_train": len(self.train_items),
            "n_val": len(self.val_items),
            "n_holdout": len(self.holdout_labels),
            "n_known": len(known),
            "n_unknown": len(unknown),
        }

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def get_loaders(self, batch_size: int = 32, test_size: float = 0.2,
                    pk_k: int = 4, num_workers: int = 4) -> Tuple[Optional[DataLoader], Optional[DataLoader]]:
        """PK 샘플링 train loader 와 순차 val loader 를 만든다."""
        if not self.label_to_idx:
            self.split(test_size=test_size)
        if not self.train_items:
            return None, None

        train_ds = CatDataset([p for p, _ in self.train_items],
                              [l for _, l in self.train_items],
                              transform=self.train_transform,
                              label_to_idx=self.label_to_idx)
        val_ds = CatDataset([p for p, _ in self.val_items],
                            [l for _, l in self.val_items],
                            transform=self.val_transform,
                            label_to_idx=self.label_to_idx)

        if pk_k > 0 and batch_size % pk_k != 0:
            LOGGER.warning(
                f"batch_size({batch_size}) is not a multiple of pk_k({pk_k}); "
                f"using P={max(1, batch_size // pk_k)}."
            )
        p = max(1, batch_size // max(1, pk_k))
        p = min(p, len(self.label_to_idx))

        sampler = PKSampler(train_ds.targets, p=p, k=pk_k,
                            num_samples=len(train_ds))
        train_loader = DataLoader(
            train_ds, batch_size=p * pk_k, sampler=sampler, drop_last=True,
            num_workers=num_workers, pin_memory=True,
            persistent_workers=num_workers > 0,
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False, drop_last=False,
            num_workers=num_workers, pin_memory=True,
            persistent_workers=num_workers > 0,
        )
        return train_loader, val_loader

    def get_openset_data(self) -> Dict[str, Any]:
        """gallery/query 항목과 unknown 마스크. 임베딩 추출은 호출부가 한다."""
        return {
            "gallery": list(self.gallery_items),
            "query": list(self.query_items),
            "unknown_mask": list(self.query_unknown_mask),
        }

    def make_eval_loader(self, items: List[Tuple[str, str]], batch_size: int = 32,
                         num_workers: int = 0) -> Optional[DataLoader]:
        """평가용 순차 loader. 라벨은 문자열 그대로 쓰므로 label_to_idx 를 요구하지 않는다."""
        if not items:
            return None
        labels = [l for _, l in items]
        ds = CatDataset([p for p, _ in items], labels,
                        transform=self.val_transform,
                        label_to_idx={l: i for i, l in enumerate(sorted(set(labels)))})
        return DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False,
                          num_workers=num_workers, pin_memory=True,
                          persistent_workers=num_workers > 0)

    def get_reid_split(self, test_size: float = 0.5) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
        """
        Splits data into gallery (for registration) and query (for validation testing).
        Ensures at least 1 image per identity is in the gallery.
        """
        gallery_data = []
        query_data = []

        unique_labels = sorted(list(set(self.labels)))
        for label in unique_labels:
            cat_paths = [p for p, l in zip(self.image_paths, self.labels) if l == label]
            if len(cat_paths) < 2:
                # If only 1 image, put it in gallery so we at least know the cat exists
                gallery_data.append((cat_paths[0], label))
                continue

            g, q = train_test_split(cat_paths, test_size=test_size, random_state=42)
            gallery_data.extend([(p, label) for p in g])
            query_data.extend([(p, label) for p in q])

        return gallery_data, query_data
