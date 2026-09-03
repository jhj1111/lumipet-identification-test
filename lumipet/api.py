"""단일 진입점 파사드.

`import lumipet` 한 줄로 학습 · 등록 · 추론 · DB 조작에 도달한다.
"""

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from lumipet.core.config import Config
from lumipet.utils import get_cfg_path

if TYPE_CHECKING:
    from lumipet.core.quality import SuitabilityReport


@dataclass
class IdentitySummary:
    """등록 개체 한 줄 요약.

    profile 은 항상 존재한다. EmbeddingStore.get_identity_profile 은 행이 없으면
    StatusLevel.UNCHECKED 리포트를 합성해 돌려주므로 None 이 되는 경로가 없다.
    """
    label: str
    embedding_count: int
    profile: "SuitabilityReport"


class ReID:
    """학습 · 등록 · 추론 · DB 조작의 단일 진입점.

    설정을 인스턴스가 소유한다. 전역 get_config() 를 바꾸지 않으므로 설정이 다른
    인스턴스를 여럿 만들어도 서로 간섭하지 않는다.
    """

    def __init__(self, cfg: Union[Config, str, Path, None] = None, **overrides: Any) -> None:
        if isinstance(cfg, Config):
            self.cfg = copy.deepcopy(cfg)
        else:
            # args=[] 가 중요하다. 생략하면 Config.load 가 sys.argv[1:] 를 읽어
            # pytest 인자를 설정으로 해석한다.
            self.cfg = Config.load(get_cfg_path(cfg), args=[])

        for key, value in overrides.items():
            if not hasattr(self.cfg, key):
                raise TypeError(
                    f"{type(self).__name__}() got an unexpected setting {key!r}. "
                    f"설정 키는 lumipet/cfg/default.yaml 을 보세요."
                )
            setattr(self.cfg, key, value)

        # 오버라이드가 device/verbose 를 바꿀 수 있으므로 부수효과는 그 뒤에 한 번 수행한다.
        from lumipet.utils import checks
        from lumipet.utils.logger import set_logging
        # pip 로 깔린 nvidia 공유 라이브러리를 먼저 올린다. onnxruntime 은 스스로
        # 찾지 못해 조용히 CPU 로 떨어진다. CUDA 가용성 판정보다 앞이어야 한다.
        checks.setup_cuda_libs()
        self.cfg.device = checks.select_device(self.cfg.device)
        set_logging(verbose=self.cfg.verbose, log_file=self.cfg.log_file)

        self._detector = None
        self._extractor = None
        self._matcher = None
        self._pipeline = None
        self._store = None

    # ------------------------------------------------------------------
    # 부품 — 필요할 때만 만든다
    # ------------------------------------------------------------------

    @property
    def store(self):
        if self._store is None:
            from lumipet.models.extractor import EmbeddingStore
            self._store = EmbeddingStore(self.cfg.db_path)
        return self._store

    @property
    def detector(self):
        if self._detector is None:
            from lumipet import container
            self._detector = container.build_detector(self.cfg)
        return self._detector

    @property
    def extractor(self):
        if self._extractor is None:
            from lumipet import container
            self._extractor = container.build_extractor(self.cfg)
        return self._extractor

    @property
    def matcher(self):
        if self._matcher is None:
            from lumipet import container
            self._matcher = container.build_matcher(self.cfg)
        return self._matcher

    @property
    def pipeline(self):
        if self._pipeline is None:
            from lumipet.models import ReIdModel
            self._pipeline = ReIdModel(self.detector, self.extractor, self.matcher, cfg=self.cfg)
        return self._pipeline

    # ------------------------------------------------------------------
    # DB 조회 — 모델을 만들지 않는다
    # ------------------------------------------------------------------

    def identities(self) -> List[IdentitySummary]:
        """등록된 개체 목록. 임베딩 개수와 적합도 프로필을 합쳐 돌려준다."""
        counts = self.store.list_labels()
        profiles = self.store.list_identity_profiles()
        labels = sorted(set(counts) | set(profiles))
        return [
            IdentitySummary(
                label=label,
                embedding_count=counts.get(label, 0),
                profile=self.store.get_identity_profile(label),
            )
            for label in labels
        ]

    def inspect(self, label: str) -> "SuitabilityReport":
        """개체 적합도 리포트. 없는 라벨이면 UNCHECKED 리포트를 돌려준다."""
        return self.store.get_identity_profile(label)

    def delete(self, label: str) -> int:
        """개체의 임베딩과 프로필을 지운다. 지운 임베딩 수를 돌려준다."""
        return self.store.delete_label(label)

    # ------------------------------------------------------------------
    # 실행
    # ------------------------------------------------------------------

    def train(self) -> Dict[str, Any]:
        """추출기를 파인튜닝한다. 트레이너의 결과 dict 를 그대로 돌려준다."""
        return self.extractor.train()

    def val(self) -> Dict[str, Any]:
        """검증셋을 평가한다. 검증기가 파이프라인을 요구한다."""
        return self.extractor.val(pipeline=self.pipeline)

    def export(self, path: Optional[str] = None) -> str:
        """추출기를 ONNX 로 내보낸다. 내보낸 경로를 돌려준다."""
        return self.extractor.export(path)

    def register(self, source: str, label: str = "") -> None:
        """이미지를 개체로 등록한다."""
        return self.extractor.register(source=source, label=label)

    def predict(self, source: Any = None, streaming: Optional[bool] = None) -> Any:
        """영상 · 이미지 · 웹캠에서 개체를 식별한다.

        source 를 생략하면 cfg.source 를 쓴다.
        """
        return self.pipeline.predict(
            source=self.cfg.source if source is None else source,
            streaming=streaming,
        )

    def migrate(self) -> int:
        """현재 모델로 DB 임베딩을 재생성한다. 재등록한 개수를 돌려준다."""
        import os

        from lumipet.utils import calculate_md5

        cursor = self.extractor.store.conn.cursor()
        cursor.execute("SELECT label, image_path FROM embeddings")
        rows = cursor.fetchall()
        if not rows:
            return 0

        valid = [(p, l) for l, p in rows if p and os.path.exists(p)]
        if not valid:
            return 0

        self.extractor.store.clear()
        registrations = [(p, l, calculate_md5(p)) for p, l in valid]
        self.extractor.register_batch_images(registrations)
        return len(registrations)
