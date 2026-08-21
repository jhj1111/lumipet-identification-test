from reid.data.loader import CatDataLoader


def test_single_root_keeps_plain_labels(dummy_dataset):
    dl = CatDataLoader(str(dummy_dataset), imgsz=32, min_images_per_id=4)
    assert "id_00" in dl.images_by_label
    assert all("/" not in lab for lab in dl.images_by_label)


def test_multi_root_adds_namespace(dummy_dataset_pair):
    dl = CatDataLoader(dummy_dataset_pair, imgsz=32, min_images_per_id=4)
    labels = set(dl.images_by_label)
    assert "ds_a/id_00" in labels and "ds_b/id_00" in labels
    assert len(labels) == 8          # 폴더명이 겹쳐도 충돌하지 않는다


def test_identity_below_minimum_is_dropped(tmp_path):
    from tests.dummy_data import make_dummy_dataset
    root = make_dummy_dataset(tmp_path / "d", n_ids=3, n_imgs=6)
    # 한 개체만 이미지를 2장으로 줄인다
    victim = sorted((root / "id_02").iterdir())
    for f in victim[2:]:
        f.unlink()

    dl = CatDataLoader(str(root), imgsz=32, min_images_per_id=4)
    assert "id_02" not in dl.images_by_label
    assert len(dl.images_by_label) == 2


def test_holdout_labels_never_appear_in_training(dummy_dataset):
    dl = CatDataLoader(str(dummy_dataset), imgsz=32, min_images_per_id=4)
    dl.split(openset_ratio=0.3, known_ratio=0.7, test_size=0.2)

    train_labels = {lab for _, lab in dl.train_items}
    val_labels = {lab for _, lab in dl.val_items}
    assert train_labels.isdisjoint(dl.holdout_labels)
    assert val_labels.isdisjoint(dl.holdout_labels)
    assert set(dl.label_to_idx) == train_labels


def test_holdout_selection_is_deterministic(dummy_dataset):
    a = CatDataLoader(str(dummy_dataset), imgsz=32, min_images_per_id=4)
    a.split(openset_ratio=0.3, known_ratio=0.7, test_size=0.2)
    b = CatDataLoader(str(dummy_dataset), imgsz=32, min_images_per_id=4)
    b.split(openset_ratio=0.3, known_ratio=0.7, test_size=0.2)
    assert a.holdout_labels == b.holdout_labels


def test_openset_split_has_known_and_unknown(dummy_dataset):
    dl = CatDataLoader(str(dummy_dataset), imgsz=32, min_images_per_id=4)
    dl.split(openset_ratio=0.3, known_ratio=0.7, test_size=0.2)
    data = dl.get_openset_data()

    gallery_labels = {lab for _, lab in data["gallery"]}
    query_labels = {lab for _, lab in data["query"]}
    assert len(gallery_labels) >= 2
    assert query_labels - gallery_labels               # 갤러리에 없는 개체가 존재
    assert len(data["unknown_mask"]) == len(data["query"])
    assert any(data["unknown_mask"]) and not all(data["unknown_mask"])


def test_get_loaders_produces_pk_batches(dummy_dataset):
    dl = CatDataLoader(str(dummy_dataset), imgsz=32, min_images_per_id=4)
    dl.split(openset_ratio=0.3, known_ratio=0.7, test_size=0.2)
    train_loader, val_loader = dl.get_loaders(batch_size=8, pk_k=4, num_workers=0)

    imgs, labels = next(iter(train_loader))
    assert imgs.shape[0] == 8
    counts = {}
    for lab in labels.tolist():
        counts[lab] = counts.get(lab, 0) + 1
    assert sorted(counts.values()) == [4, 4]
    assert len(val_loader.dataset) > 0
