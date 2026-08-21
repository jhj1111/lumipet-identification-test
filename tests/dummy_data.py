from pathlib import Path

import cv2
import numpy as np


def make_dummy_dataset(root, n_ids: int = 10, n_imgs: int = 10,
                       size: int = 64, seed: int = 0) -> Path:
    """개체별로 구분 가능한 저주파 구조 + 이미지별 변동을 가진 더미 데이터셋.

    픽셀 단위 난수 텍스처는 사전학습 백본에게 전부 같은 노이즈로 보여 임베딩이
    한 점으로 뭉친다(inter 유사도 0.99). 그러면 스모크 런이 "돌아갔다"만 말하고
    "동작한다"는 말하지 못한다. 그래서 개체마다 색상과 도형 위치·크기를 달리 주고,
    이미지마다는 이동·밝기·노이즈로 클래스 내 변동을 만든다.

    기본값(10개체 × 10장)은 아래 제약을 모두 만족한다.
      - min_images_per_id=4
      - PK 샘플러 K=4, batch_size=8 (P=2)
      - closed-set leave-one-out: 개체당 val 이미지 2장
      - open-set: openset_ratio=0.3 → holdout 3개체 (known 2 + unknown 1)
    """
    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    for i in range(n_ids):
        d = root / f"id_{i:02d}"
        d.mkdir(exist_ok=True)

        # 개체 고유 특징: 색상(hue)과 도형의 위치·크기·형태
        hue = int(180 * i / max(1, n_ids))
        fg = cv2.cvtColor(np.uint8([[[hue, 220, 230]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        bg = cv2.cvtColor(np.uint8([[[(hue + 90) % 180, 120, 60]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        cx, cy = size // 4 + (i * 7) % (size // 2), size // 4 + (i * 11) % (size // 2)
        radius = size // 8 + (i % 4) * (size // 24)

        for j in range(n_imgs):
            img = np.full((size, size, 3), bg, dtype=np.uint8)

            # 이미지별 변동: 위치 이동, 크기·밝기 흔들림
            dx, dy = rng.integers(-size // 12, size // 12 + 1, size=2)
            dr = int(rng.integers(-2, 3))
            if i % 2 == 0:
                cv2.circle(img, (int(cx + dx), int(cy + dy)), max(3, radius + dr), fg, -1)
            else:
                half = max(3, radius + dr)
                cv2.rectangle(img, (int(cx + dx - half), int(cy + dy - half)),
                              (int(cx + dx + half), int(cy + dy + half)), fg, -1)

            gain = 1.0 + float(rng.uniform(-0.15, 0.15))
            noise = rng.integers(-12, 13, size=(size, size, 3))
            img = np.clip(img.astype(float) * gain + noise, 0, 255).astype(np.uint8)

            cv2.imwrite(str(d / f"img_{j:02d}.jpg"), img)
    return root
