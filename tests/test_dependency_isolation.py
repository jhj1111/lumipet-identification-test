import subprocess
import sys


def _import_probe(statement: str) -> set:
    """서브프로세스에서 statement 를 실행한 뒤 로드된 모듈 집합을 돌려준다."""
    code = (
        "import sys, json\n"
        f"{statement}\n"
        "print(json.dumps(sorted(m for m in sys.modules "
        "if m in ('wildlife_tools', 'pytorch_metric_learning'))))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    import json
    return set(json.loads(out.stdout.strip().splitlines()[-1]))


def test_inference_path_does_not_import_training_deps():
    """추론 경로가 train extra(wildlife-tools)를 끌어오면 의존성 분리가 무의미해진다."""
    loaded = _import_probe("import lumipet.models")
    assert loaded == set(), f"추론 import 에 학습 의존성이 딸려옴: {loaded}"


def test_container_build_path_stays_clean():
    loaded = _import_probe("from lumipet.container import build_extractor, build_matcher")
    assert loaded == set(), f"container import 에 학습 의존성이 딸려옴: {loaded}"


def test_trainer_is_still_reachable():
    """지연 import 로 바꿔도 이름은 그대로 노출되어야 한다."""
    from lumipet.models.extractor.mega_descriptor import MegaDesExtractorTrainer
    assert MegaDesExtractorTrainer.__name__ == "MegaDesExtractorTrainer"
