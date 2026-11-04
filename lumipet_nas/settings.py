"""설정 모델과 로더.

기본값은 패키지의 cfg/default.yaml 에서 온다. 경로 · 패턴 · 주기 같은 환경값은
코드에 두지 않는다. LUMIPET_NAS_CONFIG 로 다른 YAML 을 쓰고, .env 나 환경변수
LUMIPET_NAS_<섹션>__<키> 로 개별 값을 덮어쓴다.
"""

import os
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Literal, Optional, Tuple, Type

from pydantic import BaseModel, ValidationError
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

DEFAULT_YAML = Path(__file__).parent / "cfg" / "default.yaml"
CONFIG_ENV = "LUMIPET_NAS_CONFIG"


class NasSection(BaseModel):
    host: str
    port: int
    probe_timeout_s: float
    mount_points: List[Path]
    registry_dir: Path
    clips_dir: Path
    results_dir: Path
    embeddings_dir: Path


class LocalSection(BaseModel):
    state_dir: Path
    embeddings_dir: Path
    min_free_gb: float


class LumipetSection(BaseModel):
    config: Optional[str] = None
    overrides: Dict[str, Any] = {}
    require_gpu: bool


class ScanSection(BaseModel):
    interval_s: float
    stable_s: float
    ignore: List[str]


class RegistrySection(BaseModel):
    sync_policy: Literal["cascade", "no_action"]
    image_extensions: List[str]
    max_delete_ratio: float
    guard_min_count: int


class ClipsSection(BaseModel):
    include: List[str]
    exclude: List[str] = []
    extensions: List[str]
    name_patterns: List[str]
    max_attempts: int


class OutputSection(BaseModel):
    fourcc: str
    ext: str


class HealthSection(BaseModel):
    warn_after_failures: int


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LUMIPET_NAS_", env_nested_delimiter="__", extra="ignore")

    nas: NasSection
    local: LocalSection
    lumipet: LumipetSection
    scan: ScanSection
    registry: RegistrySection
    clips: ClipsSection
    output: OutputSection
    health: HealthSection

    # load_settings 가 클래스 속성으로 넣어준다. 소스 우선순위를 정하는 데만 쓴다.
    yaml_file: ClassVar[Path] = DEFAULT_YAML

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        # 사용자 YAML 은 기본 YAML 위에 겹친다(중첩 키 단위 병합). 바꿀 키만 적으면 된다.
        sources = [init_settings, env_settings, dotenv_settings]
        if cls.yaml_file != DEFAULT_YAML:
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=cls.yaml_file))
        sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=DEFAULT_YAML))
        return tuple(sources)

    def local_db_path(self, extractor_weights: str) -> Path:
        """로컬 작업 DB. 임베딩은 모델마다 다르므로 가중치 이름을 따른다."""
        return self.local.embeddings_dir / f"{Path(extractor_weights).stem}.db"

    def nas_db_path(self, extractor_weights: str) -> Path:
        """NAS 사본 경로. 로컬 DB와 같은 파일명."""
        return self.nas.embeddings_dir / f"{Path(extractor_weights).stem}.db"


def load_settings(config_path: Optional[str] = None, env_file: Optional[str] = ".env") -> Settings:
    """설정을 읽는다.

    config_path(없으면 LUMIPET_NAS_CONFIG)의 YAML 을 패키지 기본 YAML 위에 겹친다.
    """
    yaml_file = Path(config_path or os.environ.get(CONFIG_ENV) or DEFAULT_YAML)
    cls = type("Settings", (Settings,), {"yaml_file": yaml_file})
    try:
        return cls(_env_file=env_file)
    except ValidationError as err:
        missing = [e["loc"] for e in err.errors() if e["type"] == "missing"]
        if not missing:
            raise
        names = ", ".join("LUMIPET_NAS_" + "__".join(str(p).upper() for p in loc) for loc in missing)
        raise ValueError(
            f"Missing environment-specific settings: {names}. "
            f"Copy .env.example to .env and fill in the values (env file used: {env_file})."
        ) from None
