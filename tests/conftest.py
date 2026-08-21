import pytest

from tests.dummy_data import make_dummy_dataset


@pytest.fixture
def dummy_dataset(tmp_path):
    """10개체 × 10장. min_images_per_id=4, PK K=4, openset_ratio=0.3 을 만족한다."""
    return make_dummy_dataset(tmp_path / "dummy", n_ids=10, n_imgs=10, size=64)


@pytest.fixture
def dummy_dataset_pair(tmp_path):
    """폴더명이 겹치는 두 루트. 라벨 네임스페이스 검증용."""
    a = make_dummy_dataset(tmp_path / "ds_a", n_ids=4, n_imgs=6, seed=1)
    b = make_dummy_dataset(tmp_path / "ds_b", n_ids=4, n_imgs=6, seed=2)
    return [str(a), str(b)]
