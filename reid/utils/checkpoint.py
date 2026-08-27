import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch


def get_random_states() -> Dict[str, Any]:
    """재개 시 데이터 순서를 이어가기 위한 RNG 상태 수집."""
    states: Dict[str, Any] = {
        "random_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return states


def _as_byte_state(state: Any) -> Any:
    """torch.load(map_location=...) 가 옮기거나 dtype을 바꾼 RNG 상태를 되돌린다.

    set_rng_state 는 CPU ByteTensor 만 받는다. 체크포인트를 map_location="cuda" 로
    읽으면 RNG 상태 텐서까지 CUDA로 옮겨져 복원이 실패한다.
    """
    if torch.is_tensor(state):
        return state.detach().cpu().to(torch.uint8)
    return state


def set_random_states(states: Optional[Dict[str, Any]]) -> None:
    """RNG 상태 복원. DataLoader worker 시드까지 재현하지는 않는다 (best effort)."""
    if not states:
        return
    if "random_rng_state" in states:
        random.setstate(states["random_rng_state"])
    if "numpy_rng_state" in states:
        np.random.set_state(states["numpy_rng_state"])
    if "torch_rng_state" in states:
        torch.set_rng_state(_as_byte_state(states["torch_rng_state"]))
    if "torch_cuda_rng_state_all" in states and torch.cuda.is_available():
        cuda_states = states["torch_cuda_rng_state_all"]
        if isinstance(cuda_states, (list, tuple)):
            cuda_states = [_as_byte_state(s) for s in cuda_states]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)


def save_checkpoint(
    path: Union[str, Path],
    *,
    model,
    objective=None,
    optimizer=None,
    scheduler=None,
    epoch: int = 0,
    cfg=None,
    meta: Optional[Dict[str, Any]] = None,
    save_rng: bool = True,
) -> None:
    """wildlife_tools.BasicTrainer와 동일한 키에 cfg/meta를 더해 저장한다.

    objective(ArcFaceLoss)를 함께 저장하지 않으면 학습된 클래스 중심 벡터 W가
    유실되어 재개 학습이 사실상 처음부터 시작된다.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ckpt: Dict[str, Any] = {"model": model.state_dict(), "epoch": int(epoch)}
    if objective is not None:
        ckpt["objective"] = objective.state_dict()
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler"] = scheduler.state_dict()
    if cfg is not None:
        ckpt["cfg"] = asdict(cfg) if is_dataclass(cfg) else dict(cfg)
    if meta is not None:
        ckpt["meta"] = dict(meta)
    if save_rng:
        ckpt["rng_states"] = get_random_states()

    torch.save(ckpt, str(path))


def load_checkpoint(path: Union[str, Path], map_location="cpu") -> Dict[str, Any]:
    """래퍼 딕셔너리와 raw state_dict 두 포맷을 읽어 항상 같은 모양으로 반환한다.

    호출부는 포맷을 몰라도 되고 언제나 ckpt["model"]을 쓴다. 추론 경로와 학습
    재개가 같은 규칙을 쓰도록 하기 위해 이 판별을 한 곳에 둔다.
    """
    obj = torch.load(str(path), map_location=map_location, weights_only=False)

    # raw state_dict의 값은 Tensor이므로, obj["model"]이 dict이면 래퍼 형식이다.
    if isinstance(obj, dict) and isinstance(obj.get("model"), dict):
        obj.setdefault("format", "wrapper")
        obj.setdefault("epoch", 0)
        return obj

    return {"model": obj, "epoch": 0, "format": "raw"}
