import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# NOTE: 이 모듈은 lumipet.core.config 를 import 하지 않는다.
# core/config.py 가 lumipet.utils 를 import 하므로 역방향 import는 순환이 된다.
# cfg 는 덕 타이핑으로만 다룬다.


class RunDirectory:
    """한 번의 학습 실행이 남기는 산출물을 관리한다."""

    def __init__(self, root: Union[str, Path] = "results/train",
                 name: str = "", timestamp: Optional[str] = None) -> None:
        stamp = timestamp or time.strftime("%Y%m%d_%H%M%S")
        folder = f"{stamp}_{name}" if name else stamp
        self.path = Path(root) / folder
        self.path.mkdir(parents=True, exist_ok=True)

        self._csv_path = self.path / "metrics.csv"
        self._columns: Optional[List[str]] = None

    @property
    def best_path(self) -> Path:
        return self.path / "best.pth"

    @property
    def last_path(self) -> Path:
        return self.path / "last.pth"

    @property
    def log_path(self) -> Path:
        return self.path / "train.log"

    def save_config(self, cfg: Any) -> None:
        """설정 스냅샷 저장. cfg 타입을 알지 못한 채 덕 타이핑으로 처리한다."""
        if hasattr(cfg, "save_config"):
            cfg.save_config(str(self.path / "config.yaml"))
        else:
            self.save_json("config.json", dict(cfg))

    def log_epoch(self, row: Dict[str, Any]) -> None:
        """metrics.csv 에 한 줄 append. 열은 첫 행으로 고정하고 누락은 빈칸으로 둔다."""
        write_header = self._columns is None and not self._csv_path.exists()
        if self._columns is None:
            self._columns = list(row.keys())

        with open(self._csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._columns, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in self._columns})

    def save_json(self, filename: str, obj: Any) -> None:
        with open(self.path / filename, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def _pct(value: Any) -> str:
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "-"


def format_banner(info: Dict[str, Any]) -> str:
    """학습 시작 배너. 유효 배치를 반드시 표기한다 — accumulation을 쓰면
    실제 반영되는 배치가 설정값과 달라져 실험 기록 비교가 어긋난다."""
    g = info.get
    batch = int(g("batch_size", 0) or 0)
    accum = int(g("accumulation_steps", 1) or 1)
    effective = batch * accum
    grad_ckpt = "on" if g("grad_checkpointing") else "off"

    lines = [
        f"══ Training run: {g('run_path', '-')} ══",
        f"Model      : {g('model_name', '-')}  (imgsz {g('imgsz', '-')}, embed {g('embed_dim', '-')})",
        f"Params     : {g('n_params_m', 0):.1f}M total / {g('n_trainable_m', 0):.1f}M trainable",
        f"Data       : {g('n_roots', '-')} roots, {g('n_ids', '-')} ids, {g('n_imgs', '-')} imgs",
        f"             train {g('n_train', '-')} / closed-val {g('n_val', '-')} / "
        f"open holdout {g('n_holdout', '-')} ids "
        f"(known {g('n_known', '-')}, unknown {g('n_unknown', '-')})",
        f"Batch      : {batch} (PK {g('pk_p', '-')}×{g('pk_k', '-')}) × accum {accum} "
        f"= effective {effective}, workers {g('num_workers', '-')}",
        f"Optim      : {g('optimizer', 'AdamW')} lr {g('lr', '-')} wd {g('weight_decay', '-')} | "
        f"{g('scheduler', '-')} warmup {g('warmup_pct', 0):.0%} | "
        f"ArcFace m={g('margin', '-')} s={g('scale', '-')}",
        f"Runtime    : {g('device', '-')}, AMP {g('amp_dtype', 'off')}, grad-checkpointing {grad_ckpt}",
        f"Resume     : {g('resume') or 'none'}",
        f"Monitor    : {g('monitor', '-')}, patience {g('patience', '-')}",
    ]
    return "\n".join(lines)


def format_epoch_line(m: Dict[str, Any]) -> str:
    """에폭 로그 두 줄. closed R1과 open mAP를 나란히 두어 과적합 격차를 보이게 한다."""
    g = m.get
    lr = g("lr")
    lr_txt = f"{float(lr):.1e}" if isinstance(lr, (int, float)) else "-"
    loss = g("loss")
    loss_txt = f"{float(loss):.3f}" if isinstance(loss, (int, float)) else "-"

    head = (
        f"Epoch {g('epoch', '-'):>2}/{g('epochs', '-')}  loss {loss_txt}  lr {lr_txt}"
        f"  {g('elapsed', '-')}  {g('img_s', 0):.1f} img/s"
        f"  VRAM {g('vram_gb', 0):.1f}GB  ETA {g('eta', '-')}"
    )
    body = (
        f"   └ closed R1 {_pct(g('closed_rank1'))} | "
        f"open mAP {_pct(g('openset_map'))} R1 {_pct(g('openset_rank1'))} "
        f"R5 {_pct(g('openset_rank5'))} | "
        f"intra {g('intra_mean', 0):.2f} inter {g('inter_mean', 0):.2f} "
        f"sep {g('separation', 0):.2f}"
    )
    if g("is_best"):
        body += "   ★ best"
    return f"{head}\n{body}"


def format_summary(s: Dict[str, Any]) -> str:
    """종료 요약. 권장 임계값을 안내하되 설정을 자동 변경하지 않음을 명시한다."""
    g = s.get
    lines = [
        "══ Training finished ══",
        f"Duration   : {g('duration', '-')}  ({g('epochs_done', '-')}/{g('epochs', '-')} epochs"
        f"{', early-stopped' if g('early_stopped') else ''})",
        f"Best       : epoch {g('best_epoch', '-')} | {g('monitor', 'metric')} {_pct(g('best_metric'))}",
        f"Weights    : {g('weights', '-')}",
        f"Similarity : intra {g('intra_mean', 0):.2f} / inter {g('inter_mean', 0):.2f} "
        f"/ separation {g('separation', 0):.2f}",
    ]

    thresholds = g("thresholds") or {}
    if thresholds:
        parts = [f"FAR {float(far):.1%} → {thr:.2f} (TAR {tar:.1%})"
                 for far, (thr, tar) in thresholds.items()]
        lines.append("Thresholds : " + " | ".join(parts))
    lines.append("             recommended_thresholds.json 참고. "
                 "config.yaml은 자동 변경하지 않습니다.")
    return "\n".join(lines)
