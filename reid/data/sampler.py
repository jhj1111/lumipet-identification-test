import random
from collections import defaultdict
from typing import Iterator, List, Optional, Sequence

from torch.utils.data import Sampler


class PKSampler(Sampler):
    """배치마다 P개체 × K장을 뽑는다.

    단순 셔플이면 배치에 같은 개체가 한 장만 들어가는 일이 잦고, 메트릭 러닝에서
    그건 낭비다. 개체당 이미지 수 편차가 큰 데이터셋에서 특히 효과가 있다.
    이미지가 K장 미만인 개체는 중복 허용으로 채운다.
    """

    def __init__(self, labels: Sequence, p: int, k: int,
                 num_samples: Optional[int] = None, seed: int = 0) -> None:
        if p < 1 or k < 1:
            raise ValueError(f"p and k must be >= 1 (got p={p}, k={k})")

        self.labels = list(labels)
        self.p, self.k = int(p), int(k)
        self.batch = self.p * self.k

        self.index_by_label = defaultdict(list)
        for idx, lab in enumerate(self.labels):
            self.index_by_label[lab].append(idx)
        self.label_list = sorted(self.index_by_label.keys())

        if self.p > len(self.label_list):
            raise ValueError(
                f"p={self.p} exceeds the number of identities ({len(self.label_list)})"
            )

        total = len(self.labels) if num_samples is None else int(num_samples)
        self.num_batches = max(1, total // self.batch)
        self.seed = seed

    def __len__(self) -> int:
        return self.num_batches * self.batch

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed)
        out: List[int] = []
        for _ in range(self.num_batches):
            for lab in rng.sample(self.label_list, self.p):
                pool = self.index_by_label[lab]
                if len(pool) >= self.k:
                    out.extend(rng.sample(pool, self.k))
                else:
                    out.extend(rng.choices(pool, k=self.k))
        return iter(out)
