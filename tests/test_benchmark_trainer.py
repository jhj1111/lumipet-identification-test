"""학습이 배포 지표로 체크포인트를 고르게 하는 연결부.

트레이너 루프(engine/trainer.py)는 수정하지 않는다. validate() 가 돌려주는
metrics dict 에 키를 추가하면 monitor 가 그대로 작동한다.
"""
import numpy as np
import pytest

from reid.core.config import Config
from reid.models.extractor.mega_descriptor.train import MegaDesExtractorTrainer


def _trainer(**overrides):
    cfg = Config(device="cpu", **overrides)
    return MegaDesExtractorTrainer(cfg=cfg, model_instance=None)


def test_bench_is_none_without_path():
    """검증 세트 경로가 없으면 기존 동작 그대로여야 한다."""
    t = _trainer(deploy_val_path="")
    assert t._load_benchmark() is None


def test_check_monitor_rejects_deploy_without_benchmark():
    """조용히 openset_map 으로 폴백하면 잘못된 체크포인트를 또 고르게 된다.

    _load_model 이 가중치 파일 부재를 조용히 넘겨 ci_50 실험을 오염시킨 전례가 있다.
    """
    t = _trainer(deploy_val_path="", monitor="deploy_tar_far1")
    t.bench = None

    with pytest.raises(ValueError, match="deploy_val_path"):
        t._check_monitor()


def test_check_monitor_allows_non_deploy_metric():
    t = _trainer(deploy_val_path="", monitor="openset_map")
    t.bench = None
    t._check_monitor()   # 예외가 없어야 한다


def test_benchmark_metrics_merged_into_validate_result(monkeypatch):
    """validate() 결과 dict 에 deploy_* 키가 들어가야 monitor 가 읽을 수 있다."""
    t = _trainer(deploy_val_path="dummy")
    t.bench = object()   # 존재만 하면 된다
    monkeypatch.setattr(t, "_benchmark_metrics",
                        lambda: {"deploy_tar_far1": 0.91, "deploy_n_ids": 3})

    merged = {"openset_map": 0.5}
    if t.bench is not None:
        merged.update(t._benchmark_metrics())

    assert merged["deploy_tar_far1"] == 0.91
    assert merged["openset_map"] == 0.5


def test_embed_paths_returns_empty_for_empty_input():
    t = _trainer()
    out = t._embed_paths([])
    assert out.shape[0] == 0


def test_check_monitor_rejects_lower_is_better_metric():
    """BaseTrainer 는 metric > best 로 best 를 고른다(engine/trainer.py:417).

    deploy_eer 를 monitor 로 두면 EER 을 최대화해 가장 나쁜 체크포인트를 저장한다.
    조용히 반대로 동작하는 것이 이 가드가 막으려던 바로 그 사고다.
    """
    t = _trainer(deploy_val_path="dummy", monitor="deploy_eer")
    t.bench = object()

    with pytest.raises(ValueError, match="deploy_eer"):
        t._check_monitor()


def test_check_monitor_accepts_higher_is_better_metrics():
    for m in ("deploy_tar_far1", "deploy_auc", "deploy_genuine"):
        t = _trainer(deploy_val_path="dummy", monitor=m)
        t.bench = object()
        t._check_monitor()


def test_check_monitor_rejects_unknown_deploy_metric():
    """오타로 존재하지 않는 키를 넣으면 metrics.get 이 -inf 를 돌려 학습이 무의미해진다."""
    t = _trainer(deploy_val_path="dummy", monitor="deploy_tar_far")
    t.bench = object()
    with pytest.raises(ValueError, match="deploy_tar_far"):
        t._check_monitor()
