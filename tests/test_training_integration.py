import csv
import shutil

import pytest

from lumipet.container import build_extractor
from lumipet.core.config import Config

TINY_MODEL = "hf-hub:BVRA/MegaDescriptor-T-224"


def _train_cfg(tmp_path, dataset, **over):
    cfg = Config()
    cfg.model_name = TINY_MODEL
    cfg.dataset_path = str(dataset)
    cfg.db_path = str(tmp_path / "test.db")
    cfg.extractor_weights = str(tmp_path / "missing.pth")
    cfg.device = "cpu"
    cfg.amp = False
    cfg.grad_checkpointing = False
    cfg.epochs = 1
    cfg.batch_size = 8
    cfg.pk_k = 4
    cfg.test_size = 0.2
    cfg.openset_ratio = 0.3
    cfg.num_workers = 0
    cfg.augment = "light"
    cfg.verbose = "WARNING"
    cfg.run_root = str(tmp_path / "runs")
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


@pytest.mark.slow
def test_one_epoch_produces_run_artifacts(tmp_path, dummy_dataset):
    cfg = _train_cfg(tmp_path, dummy_dataset)
    trainer = build_extractor(cfg)._get_trainer()
    trainer.train()

    run = trainer.run_dir.path
    for name in ("metrics.csv", "config.yaml", "last.pth",
                 "holdout_labels.json", "recommended_thresholds.json"):
        assert (run / name).exists(), name

    with open(run / "metrics.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert "openset_map" in rows[0] and "closed_rank1" in rows[0]


@pytest.mark.slow
def test_resume_roundtrip(tmp_path, dummy_dataset):
    cfg = _train_cfg(tmp_path, dummy_dataset, epochs=1)
    trainer = build_extractor(cfg)._get_trainer()
    trainer.train()
    ckpt_path = str(trainer.run_dir.last_path)

    cfg2 = _train_cfg(tmp_path, dummy_dataset, epochs=2, resume=ckpt_path)
    trainer2 = build_extractor(cfg2)._get_trainer()
    trainer2.train()
    assert trainer2.start_epoch == 1


@pytest.mark.slow
def test_resume_with_changed_labels_raises(tmp_path, dummy_dataset):
    cfg = _train_cfg(tmp_path, dummy_dataset, epochs=1)
    trainer = build_extractor(cfg)._get_trainer()
    trainer.train()
    ckpt_path = str(trainer.run_dir.last_path)

    shutil.rmtree(dummy_dataset / "id_03")          # 개체 하나 제거

    cfg2 = _train_cfg(tmp_path, dummy_dataset, epochs=2, resume=ckpt_path)
    with pytest.raises(ValueError, match="클래스|라벨"):
        build_extractor(cfg2)._get_trainer().train()


@pytest.mark.slow
def test_reset_head_allows_label_change(tmp_path, dummy_dataset):
    cfg = _train_cfg(tmp_path, dummy_dataset, epochs=1)
    trainer = build_extractor(cfg)._get_trainer()
    trainer.train()
    ckpt_path = str(trainer.run_dir.last_path)

    shutil.rmtree(dummy_dataset / "id_03")

    cfg2 = _train_cfg(tmp_path, dummy_dataset, epochs=1,
                      resume=ckpt_path, reset_head=True)
    t2 = build_extractor(cfg2)._get_trainer()
    t2.train()
    assert t2.start_epoch == 0
