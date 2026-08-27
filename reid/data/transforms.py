from torchvision import transforms

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def get_val_transform(imgsz=384):
    """검증·추론용. 증강 없음."""
    return transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
    ])


def get_train_transform(imgsz=384, level="medium"):
    """학습용 증강. level: none | light | medium | strong

    야외 환경 노이즈(조명 변화, 모션 블러, 위치 이동, 가림)를 모사한다.
    """
    level = (level or "none").lower()
    if level == "none":
        return get_val_transform(imgsz)

    ops = [transforms.Resize((imgsz, imgsz)), transforms.RandomHorizontalFlip(p=0.5)]
    if level == "light":
        ops += [transforms.ColorJitter(brightness=0.2, contrast=0.2)]
        erasing_p = 0.0
    elif level == "strong":
        ops += [
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1)),
        ]
        erasing_p = 0.5
    else:  # medium
        ops += [
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        ]
        erasing_p = 0.25

    ops += [transforms.ToTensor(), transforms.Normalize(mean=_MEAN, std=_STD)]
    if erasing_p > 0:
        ops.append(transforms.RandomErasing(p=erasing_p, scale=(0.02, 0.2)))
    return transforms.Compose(ops)


def get_transform(imgsz=384):
    """하위호환: 추론 경로(models/extractor/predict.py)가 사용한다."""
    return get_val_transform(imgsz)
