import numpy as np
import torch
import torch.nn as nn

from lumipet.utils import checkpoint as ckpt_mod


def _tiny():
    return nn.Linear(4, 3)


def test_roundtrip_preserves_all_keys(tmp_path):
    model, obj = _tiny(), _tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    path = tmp_path / "ck.pth"

    ckpt_mod.save_checkpoint(path, model=model, objective=obj, optimizer=opt,
                             scheduler=sch, epoch=7,
                             meta={"num_classes": 3, "label_to_idx": {"a": 0}})
    ck = ckpt_mod.load_checkpoint(path)

    for key in ("model", "objective", "optimizer", "scheduler", "epoch", "rng_states", "meta"):
        assert key in ck, key
    assert ck["epoch"] == 7
    assert ck["meta"]["label_to_idx"] == {"a": 0}
    assert ck["format"] == "wrapper"


def test_raw_state_dict_is_normalized(tmp_path):
    """기존 raw state_dict 파일도 {"model": ...} 형태로 정규화되어야 한다."""
    model = _tiny()
    path = tmp_path / "raw.pth"
    torch.save(model.state_dict(), path)

    ck = ckpt_mod.load_checkpoint(path)
    assert ck["format"] == "raw"
    assert set(ck["model"].keys()) == set(model.state_dict().keys())
    assert ck["epoch"] == 0


def test_loaded_state_dict_restores_weights(tmp_path):
    model = _tiny()
    path = tmp_path / "ck.pth"
    ckpt_mod.save_checkpoint(path, model=model, epoch=1, save_rng=False)

    other = _tiny()
    other.load_state_dict(ckpt_mod.load_checkpoint(path)["model"])
    for a, b in zip(model.parameters(), other.parameters()):
        assert torch.allclose(a, b)


def test_rng_roundtrip_reproduces_sequence():
    states = ckpt_mod.get_random_states()
    first = (np.random.rand(3).tolist(), torch.rand(3).tolist())
    ckpt_mod.set_random_states(states)
    second = (np.random.rand(3).tolist(), torch.rand(3).tolist())
    assert first == second


def test_save_rng_false_omits_key(tmp_path):
    path = tmp_path / "ck.pth"
    ckpt_mod.save_checkpoint(path, model=_tiny(), epoch=0, save_rng=False)
    assert "rng_states" not in ckpt_mod.load_checkpoint(path)


def test_optional_components_omitted(tmp_path):
    path = tmp_path / "ck.pth"
    ckpt_mod.save_checkpoint(path, model=_tiny(), epoch=0, save_rng=False)
    ck = ckpt_mod.load_checkpoint(path)
    assert "objective" not in ck and "optimizer" not in ck and "scheduler" not in ck


def test_set_random_states_accepts_relocated_tensor():
    """torch.load(map_location=...) 는 rng 상태 텐서까지 옮기거나 dtype을 바꾼다.

    set_rng_state 는 CPU ByteTensor 만 받으므로 복원 시 되돌려야 한다.
    """
    states = ckpt_mod.get_random_states()
    states["torch_rng_state"] = states["torch_rng_state"].to(torch.int64)
    ckpt_mod.set_random_states(states)          # 예외 없이 통과해야 한다


def test_checkpoint_roundtrip_with_device_map_location(tmp_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = tmp_path / "ck.pth"
    ckpt_mod.save_checkpoint(path, model=_tiny(), epoch=0, save_rng=True)

    ck = ckpt_mod.load_checkpoint(path, map_location=device)
    ckpt_mod.set_random_states(ck["rng_states"])
