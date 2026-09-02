import csv
import json

from lumipet.utils.run import RunDirectory, format_banner, format_epoch_line, format_summary


def test_creates_directory_and_paths(tmp_path):
    rd = RunDirectory(root=str(tmp_path), name="smoke", timestamp="20260821_120000")
    assert rd.path.is_dir()
    assert rd.path.name == "20260821_120000_smoke"
    assert rd.best_path.name == "best.pth"
    assert rd.last_path.name == "last.pth"
    assert rd.log_path.name == "train.log"


def test_name_optional(tmp_path):
    rd = RunDirectory(root=str(tmp_path), timestamp="20260821_120000")
    assert rd.path.name == "20260821_120000"


def test_log_epoch_writes_header_once_then_appends(tmp_path):
    rd = RunDirectory(root=str(tmp_path), timestamp="t")
    rd.log_epoch({"epoch": 1, "loss": 1.0})
    rd.log_epoch({"epoch": 2, "loss": 0.5})

    with open(rd.path / "metrics.csv") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["epoch", "loss"]
    assert len(rows) == 3


def test_log_epoch_keeps_columns_stable(tmp_path):
    """첫 행에 없던 키가 뒤에 와도 열이 깨지지 않는다."""
    rd = RunDirectory(root=str(tmp_path), timestamp="t")
    rd.log_epoch({"epoch": 1, "loss": 1.0})
    rd.log_epoch({"epoch": 2})                             # loss 누락
    rd.log_epoch({"epoch": 3, "loss": 0.2, "extra": 9})    # 신규 키

    with open(rd.path / "metrics.csv") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["epoch", "loss"]
    assert all(len(r) == 2 for r in rows)
    assert rows[2] == ["2", ""]


def test_save_json_roundtrip(tmp_path):
    rd = RunDirectory(root=str(tmp_path), timestamp="t")
    rd.save_json("holdout_labels.json", ["a", "b"])
    assert json.loads((rd.path / "holdout_labels.json").read_text()) == ["a", "b"]


def test_format_banner_shows_effective_batch():
    text = format_banner({"batch_size": 16, "accumulation_steps": 2, "pk_p": 4, "pk_k": 4})
    assert "16" in text and "effective 32" in text


def test_format_epoch_line_contains_both_metrics():
    line = format_epoch_line({"epoch": 3, "epochs": 15, "loss": 3.887, "lr": 4.1e-5,
                              "closed_rank1": 0.784, "openset_map": 0.412,
                              "openset_rank1": 0.521, "is_best": True})
    assert "3/15" in line
    assert "78.4" in line and "41.2" in line
    assert "best" in line.lower()


def test_format_summary_mentions_no_autoapply():
    text = format_summary({"best_epoch": 3, "best_metric": 0.412,
                           "weights": "results/train/x/best.pth",
                           "thresholds": {0.01: (0.71, 0.882)}})
    assert "config.yaml" in text


def test_run_module_does_not_import_config():
    """core/config.py 가 lumipet.utils 를 import 하므로 역방향 import는 순환이 된다."""
    source = (__import__("pathlib").Path("lumipet/utils/run.py")).read_text()
    assert "from lumipet.core.config" not in source
    assert "import Config" not in source
