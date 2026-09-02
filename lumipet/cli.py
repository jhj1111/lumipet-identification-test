import os
import sys
from pathlib import Path

from lumipet.api import ReID


USAGE = """lumipet <mode> [key=value ...]

Lumipet cat re-identification CLI

Modes
  predict    Identify cats in a video, image, or webcam stream   [source=]
  register   Register images under an identity                   [source= label=]
  list       List registered identities with a suitability summary
  inspect    Suitability report for one identity                 (requires label=)
  delete     Remove an identity and its embeddings               (requires label=)
  migrate    Rebuild database embeddings with the current model
  train      Fine-tune the feature extractor                     [dataset_path=]
  val        Evaluate on the validation set                      [dataset_path=]
  export     Export the feature extractor to ONNX

Common arguments
  source=     Input. 0 for webcam, or a file path, directory, or URL
  label=      Identity name
  db_path=    Embedding database path
  device=     cuda | cpu
  verbose=    INFO | DEBUG | WARNING | ERROR

Examples
  lumipet predict source=0
  lumipet register source=./datasets/cats label=Nabi
  lumipet inspect label=Nabi
  lumipet train dataset_path=datasets/cat_individuals_dataset epochs=10

Settings come from config.yaml, or override any key with key=value.
See lumipet/cfg/default.yaml for the full list of keys and defaults."""

HELP_FLAGS = {"-h", "--help", "help"}

def _render_identities(rows) -> None:
    from lumipet.core.quality import StatusLevel
    from lumipet.utils import LOGGER

    LOGGER.info("\n=== Registered Cats Summary ===")
    if not rows:
        LOGGER.info("No cats registered in the database.")
    else:
        for row in rows:
            prof = row.profile
            if prof.status_level == StatusLevel.UNCHECKED:
                LOGGER.info(f" - {row.label}: {row.embedding_count} embedding(s) | 적합도: [UNCHECKED] (미검사 상태)")
            else:
                LOGGER.info(
                    f" - {row.label}: {row.embedding_count} embedding(s) | 적합도: {prof.total_score:.1f}점 [{prof.status_level.value}]"
                )
    LOGGER.info("===============================\n")


def _render_report(prof) -> None:
    from lumipet.utils import LOGGER

    LOGGER.info("\n" + "=" * 60)
    LOGGER.info(f"[Re-ID 적합성 진단 리포트] 대상: '{prof.label}' (등록 사진 {prof.sample_count}장)")
    LOGGER.info("-" * 60)
    LOGGER.info(f"▶ 종합 적합성 점수: {prof.total_score:.1f}점 / 100점 [{prof.status_level.value}]")
    LOGGER.info("\n[세부 지표 내역]")
    LOGGER.info(f" • 평균 화질 점수   : {prof.quality_avg:.1f} / 100점")
    LOGGER.info(f" • 개체 일관성 점수 : {prof.consistency_score:.1f} / 25점")
    LOGGER.info(f" • 포즈 다양성 점수 : {prof.diversity_score:.1f} / 25점")

    if prof.recommendations:
        LOGGER.info("\n[💡 추천 개선 가이드]")
        for idx, rec in enumerate(prof.recommendations, 1):
            LOGGER.info(f" {idx}. {rec}")
    LOGGER.info("=" * 60 + "\n")


def main() -> None:
    # 도움말은 CUDA 초기화와 YAML 로딩보다 앞이다. lumipet -h 가 즉시 떠야 한다.
    if len(sys.argv) > 1 and sys.argv[1] in HELP_FLAGS:
        print(USAGE)
        return

    from lumipet.utils import setup_cuda_libs, set_logging, LOGGER, get_cfg_path
    from lumipet.core.config import Config
    setup_cuda_libs()

    cfg = Config.load(get_cfg_path(), args=sys.argv[1:])
    if len(sys.argv) > 1 and "=" not in sys.argv[1]:
        cfg.mode = sys.argv[1]
    if isinstance(cfg.source, str) and cfg.source.isdigit():
        cfg.source = int(cfg.source)

    # label 기본값이 "Unknown" 이라 "안 줬다" 와 "Unknown 을 줬다" 가 구분되지 않는다.
    # argv 에 label= 이 있었는지로 판정한다.
    label_given = any(a.startswith("label=") for a in sys.argv[1:])

    r = ReID(cfg)

    if cfg.mode == "list":
        _render_identities(r.identities())

    elif cfg.mode == "inspect":
        if not label_given:
            LOGGER.error("Please specify the label to inspect, e.g., 'lumipet inspect label=Nabi'")
            return
        _render_report(r.inspect(cfg.label))

    elif cfg.mode == "delete":
        if not label_given:
            LOGGER.error("Please specify the label to delete, e.g., 'lumipet delete label=Nabi'")
            return
        count = r.delete(cfg.label)
        LOGGER.info(f"Deleted {count} embedding(s) and profile for label: {cfg.label}")

    elif cfg.mode == "migrate":
        count = r.migrate()
        if count == 0:
            LOGGER.error("No records to migrate.")
        else:
            LOGGER.info(f"Migration completed successfully with quality verification. ({count} images)")

    elif cfg.mode == "predict":
        r.predict(cfg.source)

    elif cfg.mode == "export":
        r.export()

    elif cfg.mode == "register":
        source = ""
        # ReID(cfg) 가 설정을 깊은 복사하므로 cfg 가 아니라 r.cfg 를 고쳐야 반영된다.
        r.cfg.show = False
        if isinstance(cfg.source, (str, Path)) and os.path.exists(cfg.source):
            source = cfg.source
        elif os.path.isdir(cfg.dataset_path):
            source = cfg.dataset_path
        r.register(source=source, label=cfg.label)

    elif cfg.mode == "train":
        r.train()

    elif cfg.mode == "val":
        r.val()

    else:
        LOGGER.error(f"Unknown mode: {cfg.mode}")
        print(USAGE)


if __name__ == "__main__":
    main()
