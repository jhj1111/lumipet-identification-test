import math

import pytest
import torch
import torch.nn as nn

from lumipet.core.config import Config
from lumipet.engine.trainer import BaseTrainer


class _CountingTrainer(BaseTrainer):
    """optimizer.step 호출 횟수를 세는 최소 트레이너."""

    def __init__(self, cfg, n_batches=5, loss_values=None):
        super().__init__(cfg)
        self.n_batches = n_batches
        self.loss_values = loss_values
        self.step_calls = 0
        self.validate_calls = 0
        self._metrics = [0.1, 0.2, 0.15, 0.15, 0.15, 0.15, 0.15]

    def get_model(self):
        return nn.Linear(4, 2)

    def get_dataloader(self):
        data = [(torch.randn(2, 4), torch.tensor([0, 1])) for _ in range(self.n_batches)]
        return data, data

    def compute_loss(self, outputs, targets):
        if self.loss_values is not None:
            return torch.tensor(self.loss_values[0], requires_grad=True)
        return outputs.pow(2).mean()

    def validate(self):
        m = self._metrics[min(self.validate_calls, len(self._metrics) - 1)]
        self.validate_calls += 1
        return m

    def save_model(self):
        pass

    def get_save_path(self):
        return str(self.run_dir.last_path)

    def _make_optimizer(self):
        opt = torch.optim.SGD(self.model.parameters(), lr=1e-3)

        # step을 monkey-patch하면 OneCycleLR이 생성 시 step.__func__를 찾다가 깨진다.
        # torch가 제공하는 공식 훅을 쓴다.
        def _count(optimizer, args, kwargs):
            self.step_calls += 1

        opt.register_step_post_hook(_count)
        return opt


def _cfg(tmp_path, **over):
    cfg = Config()
    cfg.device = "cpu"
    cfg.amp = False
    cfg.epochs = 1
    cfg.patience = 5
    cfg.scheduler = "none"
    cfg.num_workers = 0
    cfg.run_root = str(tmp_path)
    cfg.verbose = "WARNING"
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def test_accumulation_halves_optimizer_steps(tmp_path):
    t = _CountingTrainer(_cfg(tmp_path, accumulation_steps=2), n_batches=6)
    t.train()
    assert t.step_calls == 3


def test_leftover_batches_are_flushed(tmp_path):
    """배치 5개 / accum 2 → step 3회 (마지막 flush 포함)."""
    t = _CountingTrainer(_cfg(tmp_path, accumulation_steps=2), n_batches=5)
    t.train()
    assert t.step_calls == 3


def test_onecycle_total_steps_matches_actual(tmp_path):
    """total_steps가 어긋나면 스케줄러가 ValueError를 던진다."""
    cfg = _cfg(tmp_path, scheduler="onecycle", accumulation_steps=2, epochs=2)
    t = _CountingTrainer(cfg, n_batches=5)
    t.train()                                   # 예외 없이 완주해야 한다
    assert t.step_calls == math.ceil(5 / 2) * 2


def test_early_stopping_triggers(tmp_path):
    t = _CountingTrainer(_cfg(tmp_path, epochs=10, patience=2), n_batches=2)
    t.train()
    assert t.validate_calls < 10                # 조기 종료로 전부 돌지 않는다


def test_nan_loss_is_skipped(tmp_path):
    t = _CountingTrainer(_cfg(tmp_path, accumulation_steps=1),
                         n_batches=3, loss_values=[float("nan")])
    t.train()
    assert t.step_calls == 0                    # 전부 스킵


def test_run_directory_artifacts_created(tmp_path):
    t = _CountingTrainer(_cfg(tmp_path), n_batches=2)
    t.train()
    assert (t.run_dir.path / "metrics.csv").exists()
    assert (t.run_dir.path / "config.yaml").exists()
    assert t.run_dir.last_path.exists()


def test_amp_disabled_path_runs(tmp_path):
    _CountingTrainer(_cfg(tmp_path, amp=False), n_batches=2).train()


def test_best_epoch_is_restored_on_resume(tmp_path):
    """재개 후 지표가 갱신되지 않아도 종료 요약이 이전 best epoch을 알아야 한다."""
    t1 = _CountingTrainer(_cfg(tmp_path, epochs=1), n_batches=2)
    t1.train()
    assert t1.best_epoch == 1

    t2 = _CountingTrainer(
        _cfg(tmp_path, epochs=2, resume=str(t1.run_dir.last_path)), n_batches=2
    )
    t2._metrics = [0.05] * 5          # 이전 best(0.1)보다 낮아 갱신되지 않는다
    t2.train()
    assert t2.best_metric == 0.1
    assert t2.best_epoch == 1


def test_raw_checkpoint_resume_starts_at_zero(tmp_path):
    """raw state_dict 는 epoch 정보를 갖고 있지 않으므로 0부터 시작해야 한다."""
    raw = tmp_path / "raw.pth"
    torch.save(nn.Linear(4, 2).state_dict(), raw)

    t = _CountingTrainer(_cfg(tmp_path, epochs=2, resume=str(raw)), n_batches=2)
    t.train()
    assert t.start_epoch == 0


def test_embedding_size_mismatch_raises(tmp_path):
    """정체성 필드 불일치는 다른 백본의 체크포인트를 이어받는 사고다."""
    from types import SimpleNamespace

    t1 = _CountingTrainer(_cfg(tmp_path, epochs=1), n_batches=2)
    t1.model_instance = SimpleNamespace(embedding_size=8)
    t1.train()

    t2 = _CountingTrainer(
        _cfg(tmp_path, epochs=1, resume=str(t1.run_dir.last_path)), n_batches=2
    )
    t2.model_instance = SimpleNamespace(embedding_size=16)
    with pytest.raises(ValueError, match="embedding_size"):
        t2.train()
