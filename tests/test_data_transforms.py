import numpy as np
import torch
from PIL import Image

from lumipet.data.transforms import get_train_transform, get_transform, get_val_transform


def _img():
    return Image.fromarray(
        np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    )


def test_val_transform_is_deterministic():
    t, im = get_val_transform(32), _img()
    assert torch.allclose(t(im), t(im))


def test_train_transform_is_random():
    torch.manual_seed(0)
    t, im = get_train_transform(32, "medium"), _img()
    assert not torch.allclose(t(im), t(im))


def test_train_none_falls_back_to_val():
    t, im = get_train_transform(32, "none"), _img()
    assert torch.allclose(t(im), get_val_transform(32)(im))


def test_output_shape_matches_imgsz():
    assert get_train_transform(48, "strong")(_img()).shape == (3, 48, 48)
    assert get_val_transform(48)(_img()).shape == (3, 48, 48)


def test_legacy_get_transform_still_exists():
    """models/extractor/predict.py 가 사용 중이다."""
    assert get_transform(32)(_img()).shape == (3, 32, 32)
