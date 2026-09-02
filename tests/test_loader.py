from lumipet.data.loader import CatDataLoader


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


def _named_dataset(tmp_path, name, ids, n_imgs=6):
    """디렉터리 이름을 지정한 더미 데이터셋. 중복 개체 병합 맵 검증용."""
    from tests.dummy_data import make_dummy_dataset
    root = make_dummy_dataset(tmp_path / name, n_ids=len(ids), n_imgs=n_imgs)
    for src, dst in zip(sorted(p for p in root.iterdir() if p.is_dir()), ids):
        src.rename(root / dst)
    return root


def test_duplicate_identities_are_merged(tmp_path):
    # 0325~0326~0327 은 같은 고양이가 세 번호로 등록된 전이 그룹이다
    root = _named_dataset(tmp_path, "cat_individuals_cropped", ["0325", "0326", "0327", "0001"])
    dl = CatDataLoader(str(root), imgsz=32, min_images_per_id=4)

    assert set(dl.images_by_label) == {"0325", "0001"}
    assert len(dl.images_by_label["0325"]) == 18


def test_merged_group_drops_identical_images(tmp_path):
    import shutil
    root = _named_dataset(tmp_path, "cat_individuals_cropped", ["0258", "0259"])
    shutil.copy(sorted((root / "0258").iterdir())[0], root / "0259" / "copied.jpg")

    dl = CatDataLoader(str(root), imgsz=32, min_images_per_id=4)
    assert len(dl.images_by_label["0258"]) == 12      # 6 + 7 중 내용이 같은 1장 제거


def test_labels_outside_the_merge_map_are_untouched(tmp_path):
    root = _named_dataset(tmp_path, "other_dataset", ["0325", "0326"])
    dl = CatDataLoader(str(root), imgsz=32, min_images_per_id=4)
    assert set(dl.images_by_label) == {"0325", "0326"}


def test_minimum_image_count_is_applied_after_merging(tmp_path):
    root = _named_dataset(tmp_path, "cat_individuals_cropped", ["0325", "0326"], n_imgs=3)
    dl = CatDataLoader(str(root), imgsz=32, min_images_per_id=4)

    assert set(dl.images_by_label) == {"0325"}        # 3+3 이라 병합 후에는 살아남는다
    assert len(dl.images_by_label["0325"]) == 6


def test_merged_group_drops_reencoded_copies(tmp_path):
    # 실제 데이터셋의 중복은 바이트가 다르다. 같은 사진을 다른 품질로 다시 저장한 것들이다.
    import cv2
    import numpy as np

    root = _named_dataset(tmp_path, "cat_individuals_cropped", ["0258", "0259"])
    photo = np.zeros((512, 512, 3), np.uint8)
    photo[:, :, 0] = np.linspace(20, 200, 512, dtype=np.uint8)
    photo[:, :, 1] = np.linspace(200, 20, 512, dtype=np.uint8)[:, None]
    cv2.circle(photo, (300, 180), 90, (240, 40, 40), -1)

    cv2.imwrite(str(root / "0258" / "photo.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(root / "0259" / "photo.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 70])
    assert (root / "0258" / "photo.jpg").read_bytes() != (root / "0259" / "photo.jpg").read_bytes()

    dl = CatDataLoader(str(root), imgsz=32, min_images_per_id=4)
    assert len(dl.images_by_label["0258"]) == 13      # 6 + 6 + 같은 사진 2장 중 1장
