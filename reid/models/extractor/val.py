from typing import Any, Optional

import cv2
import numpy as np

from reid.benchmark import BenchmarkSet, evaluate
from reid.engine.validator import BaseValidator
from reid.utils.logger import LOGGER


class ExtractorValidator(BaseValidator):
    """배포 도메인 벤치마크로 Re-ID 성능을 잰다.

    이전 구현은 dataset_path 의 사진을 동적 분할해 정확도를 쟀는데, 학습 홀드아웃과
    같은 도메인이라 배포 성능 저하를 감지하지 못했다(명세 §1). 지연 측정은
    PipelineProfiler 와 중복이라 제거했다.
    """

    def _split_path(self, split: str) -> str:
        key = "deploy_val_path" if split == "val" else "deploy_test_path"
        return getattr(self.cfg, key, "")

    def validate(self, pipeline: Optional[Any] = None) -> dict:
        split = str(getattr(self.cfg, "split", "test"))
        path = self._split_path(split)
        if not path:
            key = "deploy_val_path" if split == "val" else "deploy_test_path"
            raise ValueError(
                f"{key} 가 비어 있다. 벤치마크 경로를 지정할 것 "
                f"(python -m reid.benchmark.build 로 생성)."
            )
        if pipeline is None:
            raise ValueError("pipeline 이 필요하다.")

        bench = BenchmarkSet.load(
            path, max_covered=getattr(self.cfg, "deploy_val_max_covered", None))
        LOGGER.info(f"[{split}] 벤치마크 {len(bench.items)} crops, "
                    f"갤러리 {len(bench.gallery_paths)}장")

        batch = int(getattr(self.cfg, "batch_size", 32))

        def embed(paths):
            """크롭을 배치로 나눠 추출한다.

            읽기 실패를 건너뛰면 임베딩 개수가 라벨 개수와 어긋나 조용히 잘못된
            지표가 나온다. 한 장이라도 못 읽으면 멈춘다.
            """
            out = []
            for i in range(0, len(paths), batch):
                crops = []
                for p in paths[i:i + batch]:
                    im = cv2.imread(p)
                    if im is None:
                        raise FileNotFoundError(f"벤치마크 크롭을 읽지 못했다: {p}")
                    crops.append(im)
                out.append(np.asarray(pipeline.extractor.predict_batch(crops),
                                      dtype=np.float32))
            return np.vstack(out) if out else np.empty((0, 0), dtype=np.float32)

        far = float(getattr(self.cfg, "deploy_val_far", 0.01))
        window = int(getattr(self.cfg, "deploy_val_window", 10))
        q = bench.accumulate(embed(bench.paths), window)
        g = embed(bench.gallery_paths)

        res = evaluate(
            bench, q, g, bench.gallery_labels, far=far,
            min_samples=int(getattr(self.cfg, "deploy_val_min_samples", 30)),
            bootstrap=int(getattr(self.cfg, "deploy_val_bootstrap", 0)),
        )

        def ci(key):
            v = res.get(f"{key}_ci")
            return f" [{v[0] * 100:.1f}–{v[1] * 100:.1f}]" if v else ""

        LOGGER.info(
            f"TAR@FAR{far * 100:.0f}% = {res['deploy_tar_far1'] * 100:.1f}%{ci('deploy_tar_far1')} | "
            f"EER {res['deploy_eer'] * 100:.2f}%{ci('deploy_eer')} | "
            f"AUC {res['deploy_auc']:.4f} | 개체 {res['deploy_n_ids']}마리"
        )
        if res.get("deploy_bootstrap"):
            LOGGER.info(f"  95% 신뢰구간은 트랙 {len(bench.track_indices)}개를 "
                        f"{res['deploy_bootstrap']}회 복원추출한 결과다 "
                        f"(크롭이 아니라 트랙이 실효 표본이다)")
        for label, d in sorted(res["per_identity"].items()):
            LOGGER.info(f"  {label:<10} TAR {d['tar'] * 100:5.1f}%  EER {d['eer'] * 100:5.2f}%  "
                        f"genuine {d['genuine_mean']:.3f}  n={d['n_genuine']}")
        return res
