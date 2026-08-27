# 학습(`train`)과 평가(`val`) 가이드

추출기(Re-ID 임베딩 모델)를 학습하고 평가하는 방법을 다룹니다.
설치·CLI 전반은 저장소 루트의 `README.md` 를 보세요.

---

## 1. 두 모드가 각각 무엇을 재는가

| 모드 | 대상 | 평가 세트 | 쓰는 때 |
|---|---|---|---|
| `train` | 학습 + 매 epoch 자동 평가 | `dataset_path` 에서 떼어낸 **개체 홀드아웃** | 체크포인트 선택, 학습 상태 판단 |
| `val` | 학습된 가중치 | **지정한 데이터셋 전체** | 일반화 성능 보고, 두 체크포인트 비교 |

핵심 차이는 **개체가 겹치는가** 입니다.

- `train` 의 홀드아웃은 같은 데이터셋에서 떼어낸 개체입니다. 촬영 조건·전처리가 학습셋과 같아
  실제 배포 환경보다 후하게 나옵니다.
- `val` 에 **학습에 쓰지 않은 데이터셋**을 주면 교차 데이터셋(cross-dataset) 평가가 됩니다.
  Re-ID 에서 일반화를 보고하는 표준 방식이고, 홀드아웃만으로는 안 보이는 도메인 이동을 드러냅니다.

두 지표는 같은 개방형 프로토콜(`reid/data/loader.py:build_openset_items`)을 쓰므로 서로 견줄 수 있습니다.

---

## 2. 빠른 시작

```bash
# 학습 — 사전학습 백본에서 시작
reid train dataset_path=datasets/my_dataset epochs=10 name=my-run

# 학습 — 기존 체크포인트의 백본을 이어받아 시작 (헤드는 새로 만든다)
reid train dataset_path=datasets/my_dataset extractor_weights=weights/prev.pth lr=3e-5

# 평가 — 학습에 쓰지 않은 데이터셋으로 교차 검증
reid val dataset_path=datasets/other_dataset extractor_weights=results/train/<런>/best.pth
```

설정 우선순위는 **`reid/cfg/default.yaml` → `config.yaml` → CLI 인자** 입니다.
`config.yaml` 은 gitignore 대상(로컬 실험용)이라 여기 남은 값이 조용히 덮어쓸 수 있습니다.
**실험을 재현하려면 중요한 값은 CLI 에 명시하세요.**

---

## 3. `train` 파라미터

### 3.1 데이터

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `dataset_path` | `datasets/` | `<루트>/<개체>/**.jpg` 구조. 리스트로 여러 루트를 줄 수 있고, 그때는 라벨에 `<루트명>/` 이 붙어 개체가 섞이지 않습니다 |
| `min_images_per_id` | 4 | 이보다 적은 개체는 제외. **개체 단위로 합산한 뒤** 판정합니다 |
| `test_size` | 0.2 | 학습 개체 안에서 closed-set val 로 뗄 비율 |
| `openset_ratio` | 0.1 | **학습에서 완전히 제외**할 개체 비율. 이 개체들이 개방형 홀드아웃이 됩니다 |
| `openset_known_ratio` | 0.7 | 홀드아웃 중 갤러리에 등록할 비율. 나머지는 미등록(unknown) 개체로 FAR 계산에 쓰입니다 |
| `imgsz` | 384 | 백본 입력 크기. 백본 기본값과 다르면 자동으로 맞춰집니다 |
| `augment` | `medium` | `none` / `light` / `medium` / `strong` |

홀드아웃은 무작위가 아니라 **이미지 장수로 정렬한 계통 추출**입니다(결정적이고 분포 대표성이 있습니다).
따라서 **개체의 장수가 바뀌면 홀드아웃 구성이 통째로 바뀝니다.** 데이터셋을 손본 뒤 이전 런과
지표를 직접 비교하면 안 되는 이유입니다.

### 3.2 최적화

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `epochs` | 5 | `scheduler=onecycle` 이면 **lr 곡선 전체가 이 값에 묶입니다** |
| `lr` | 5e-5 | onecycle 의 최대 lr |
| `optimizer` | `AdamW` | |
| `weight_decay` | 0.05 | |
| `scheduler` | `onecycle` | `onecycle` / `cosine` / `none` |
| `warmup_pct` | 0.1 | onecycle 워밍업 구간 비율 |
| `batch_size` | 32 | PK 샘플러의 P = `batch_size // pk_k` 로 결정됩니다 |
| `pk_k` | 4 | 한 배치에 개체당 K장. 기본값이면 개체 8 × 4장 |
| `accumulation_steps` | 1 | VRAM 이 모자랄 때 유효 배치를 키우는 수단 |
| `amp` / `amp_dtype` | True / `bf16` | |
| `grad_checkpointing` | True | 속도를 약 30% 내주고 활성화 메모리를 크게 절약 |
| `num_workers` | 4 | |

### 3.3 손실(ArcFace)

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `arcface_margin` | 0.35 | 클래스 간 각도 여유. 올리면 분리가 세지지만 수렴이 불안정해집니다 |
| `arcface_scale` | 64.0 | 로짓 스케일. 크면 학습이 공격적입니다 |

ArcFace 분류 헤드의 열 수는 **학습 개체 수**입니다. 개체 수가 바뀌면 헤드 크기도 바뀝니다(§6 참조).

### 3.4 체크포인트와 종료

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `monitor` | `openset_map` | best 를 고르는 지표. **클수록 좋은 지표만** 넣으세요 — 트레이너가 `metric > best` 로 판단합니다 |
| `patience` | 5 | 개선 없이 이만큼 지나면 조기 종료 |
| `extractor_weights` | — | 시작 가중치. **백본만** 읽고 헤드·옵티마이저는 새로 만듭니다 |
| `resume` | `""` | 학습 재개. 헤드·옵티마이저·스케줄러·에폭까지 이어받습니다 |
| `reset_head` | False | `resume` 하면서 라벨 구성이 바뀐 경우, 백본만 이어받습니다 |
| `name` | `""` | 런 디렉터리 이름 꼬리표 |
| `run_root` | `results/train` | |

### 3.5 산출물

```
results/train/<타임스탬프>_<name>/
├── best.pth                      # monitor 기준 최고 epoch
├── last.pth                      # 마지막 epoch
├── metrics.csv                   # epoch 별 지표 (아래 §4)
├── config.yaml                   # 그 런의 해석된 설정 전체 — 재현의 근거
├── holdout_labels.json           # 어떤 개체를 홀드아웃으로 뺐는지
├── recommended_thresholds.json   # FAR 목표별 임계값과 그때의 TAR
└── train.log
```

`config.yaml` 과 `holdout_labels.json` 을 남기는 이유는, 나중에 두 런을 비교할 때
**같은 조건이었는지 확인할 수 있어야** 하기 때문입니다. 비교 전에 먼저 이 두 파일을 견주세요.

---

## 4. 지표 읽는 법

`metrics.csv` 의 컬럼입니다.

| 컬럼 | 의미 | 읽는 법 |
|---|---|---|
| `train_loss` | ArcFace 손실 | **절대값 비교 무의미.** `margin`/`scale` 이 바뀌면 스케일이 통째로 달라집니다. 감소 추세만 봅니다 |
| `closed_rank1` | 학습 개체의 val 이미지 Rank-1 | 학습에 쓴 개체입니다. **외우면 오릅니다.** 성능이 아니라 과적합 신호로 씁니다 |
| `openset_rank1` / `openset_rank5` | 홀드아웃 개체 Rank-1/5 | 처음 보는 개체. 갤러리에서 맞는 개체를 몇 위 안에 찾는가 |
| `openset_map` | 홀드아웃 mAP | **주 지표.** 전체 순위를 반영해 Rank-1 보다 분산이 작습니다 |
| `intra_mean` | 같은 개체끼리 평균 유사도 | 높을수록 좋음 |
| `inter_mean` | 다른 개체끼리 평균 유사도 | **0 에 가까울수록 좋음** |
| `separation` | `intra_mean − inter_mean` | 임베딩 품질의 실질 지표 |
| `thr_far1` / `tar_at_far1` | FAR 1% 임계값과 그때의 TAR | 운영 지표. "미등록 개체를 100번 중 1번 잘못 받아들이는 임계값에서, 등록된 개체를 몇 % 맞히는가" |

### 판단 규칙

- **과적합**: `closed_rank1` 은 오르는데 `openset_map` 이 평평하거나 내려간다 → 그 지점부터는 외우기만 합니다.
- **과소적합**: `intra_mean` 이 낮고 `separation` 이 안 벌어진다 → lr 이 낮거나 epoch 이 모자랍니다.
- **불안정**: epoch 마다 `openset_map` 이 크게 튄다 → lr 또는 `arcface_scale` 이 큽니다.
- **Rank-1 은 높은데 TAR 이 낮다** → 순위는 매기지만 **임계값으로 자를 수 없는 상태**입니다.
  genuine 과 impostor 분포가 겹쳐 있다는 뜻이라, 등록/거절이 필요한 운영에서는 이쪽이 더 중요합니다.

### 몇 %p 차이를 믿어도 되는가

홀드아웃 개체 수가 곧 유효 표본입니다. 개체가 50 안팎이면 지표의 95% 구간은 흔히 ±5~8%p 입니다.   
**epoch 간 1~2%p 차이는 노이즈로 보세요.** 두 체크포인트를 진지하게 비교하려면
`val` 의 신뢰구간(§7)을 쓰고, 그래도 구간이 겹치면 "구분할 수 없다"가 정답입니다.

---

## 5. 하이퍼파라미터 조절 — 증상에서 출발하기

**한 번에 하나만 바꾸고, 판단은 `openset_map` 과 `separation` 으로 합니다.**
`train_loss` 나 `closed_rank1` 이 좋아진 것은 근거가 아닙니다.

| 증상 | 먼저 의심할 것 | 조치 |
|---|---|---|
| best epoch 가 아주 이르다 (1~3) | lr 과다 · 정규화 부족 | `patience` 를 줄여 시간을 아끼고, `augment` 를 한 단계 올린 뒤, 그래도 이르면 `lr` 을 절반으로 |
| `closed_rank1` 만 계속 오른다 | 과적합 | `augment` ↑, `weight_decay` ↑, epoch 축소. 데이터가 늘릴 수 있으면 그게 1순위 |
| `openset_map` 이 epoch 마다 크게 튄다 | lr · scale 과다 | `lr` ↓, `arcface_scale` 64 → 48 |
| `separation` 이 안 벌어진다 | 과소적합 | `lr` ↑, epoch ↑, `weight_decay` ↓ |
| `inter_mean` 이 0.1 이상에서 안 내려간다 | 마진 부족 또는 라벨 노이즈 | `arcface_margin` 0.35 → 0.4 를 시도하되, **같은 개체가 다른 라벨로 들어가 있지 않은지 먼저 확인** |
| VRAM 부족 | | `batch_size` ↓ + `accumulation_steps` ↑, `grad_checkpointing=True`, `imgsz` ↓ |
| epoch 이 너무 느리다 | | `num_workers` ↑, `grad_checkpointing=False`(VRAM 여유 있을 때), `amp_dtype=bf16` |

### 값별 지침

- **`lr`** — 파인튜닝이므로 1e-5 ~ 5e-5 범위가 보통입니다. 사전학습 백본이 이미 좋을수록 낮게 잡습니다.
- **`epochs` + `onecycle`** — 스케줄이 총 epoch 에 묶입니다. `epochs` 를 바꾸면 lr 궤적 자체가 달라져
  **다른 실험이 됩니다.** A/B 비교에서는 `epochs` 를 고정하세요.
- **`patience`** — best 가 나온 epoch 보다 조금만 크게. best 가 3인데 patience 가 5면 GPU 시간의 절반을 버립니다.
- **`pk_k`** — 올리면 배치 안 개체 수(P)가 줄어 클래스 간 학습이 약해집니다.
  개체당 이미지가 20장 수준이면 4가 무난하고, 개체당 수백 장이면 8도 고려할 만합니다.
- **`arcface_margin`** — `inter_mean` 이 이미 0에 가까우면 올릴 이유가 없습니다. 분리가 안 될 때만 손댑니다.
- **`arcface_scale`** — 데이터가 작을수록 낮추는 쪽(32~48)이 안정적입니다.
- **`augment`** — 데이터를 늘릴 수 없을 때 과적합에 쓰는 정공법입니다. 다만 `strong` 이 도메인을 왜곡하면
  (예: 색으로 개체를 구분하는 데이터에서 강한 색 변형) 오히려 해롭습니다.

### 예시 — 2026-08-27 `ci-crop-dedup` 런 해석

```
epoch 1  loss 27.4  closed 93.9  openset_map 95.9   ★best
epoch 3  loss  8.3  closed 95.7  openset_map 96.1   ★best
epoch 8  loss  1.6  closed 96.4  openset_map 95.8   (patience 5 로 조기 종료)
```

읽는 순서:

1. `train_loss` 가 17배 줄었는데 `openset_map` 은 95.9 → 96.1 → 95.8. **손실 감소가 일반화로 이어지지 않았습니다.**
2. `closed_rank1` 은 93.9 → 96.4 로 계속 상승. 1번과 합치면 **뒤쪽 5 epoch 는 학습 개체를 외운 것**입니다.
3. best 가 epoch 3. 직전 런도 best 가 epoch 5 였습니다 → 이 데이터·백본 조합에서 **15 epoch 스케줄은 과합니다.**

그래서 이 런의 다음 실험 순서는 `patience` 5→3 (시간 절약) → `augment` medium→strong (과적합 정공법)
→ 그래도 이르면 `lr` 5e-5→3e-5 입니다. `arcface_margin` 은 `inter_mean` 이 0.01~0.03 으로 이미
충분히 분리되어 손대지 않습니다.

---

## 6. `train` 에서 자주 만나는 오류

**`ValueError: ... 클래스 ... 라벨 ...` (resume 시)**
체크포인트의 ArcFace 헤드 열 수와 현재 학습 개체 수가 다릅니다. 데이터셋에서 개체가 늘거나 줄면 발생합니다.
백본만 이어받으려면 `reset_head=True`, 또는 `resume` 대신 `extractor_weights` 로 지정하세요
(`extractor_weights` 는 애초에 백본만 읽습니다).

**`monitor` 로 지정한 지표가 로그에 없다**
`metrics.get(monitor, -inf)` 라 조용히 아무 체크포인트도 best 가 되지 않습니다.
§4 의 컬럼 이름 중 **클수록 좋은 것**만 넣으세요.

**개체가 통째로 스킵된다**
`min_images_per_id` 미달입니다. 로그의 `Skipped N identity(ies)` 를 확인하세요.
실제 학습 개체 수는 데이터셋 폴더 수가 아니라 이 로그 뒤의 수치입니다.

---

## 7. `val` — 임의 데이터셋 개방형 평가

```bash
reid val dataset_path=datasets/other_dataset \
         extractor_weights=results/train/<런>/best.pth
```

### 하는 일

1. `dataset_path` 의 개체를 장수 내림차순으로 정렬해 앞 `openset_known_ratio`(기본 0.7)를 **등록 개체**로 둡니다.
2. 등록 개체는 앞 절반이 갤러리, 뒤 절반이 query. **나머지 개체는 전부 미등록 query** 입니다.
3. 크롭을 **검출기를 거치지 않고 바로** 추출기에 넣습니다. 이미 개체별 크롭 폴더이고,
   크롭에 검출기를 다시 돌리면 검출 실패한 이미지가 조용히 빠져 지표가 왜곡되기 때문입니다.
   검출기까지 포함한 통합 동작은 `predict` 로 확인하세요.

### 파라미터

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `dataset_path` | — | 평가할 데이터셋 루트 |
| `extractor_weights` | — | 평가할 체크포인트 |
| `openset_known_ratio` | 0.7 | 갤러리에 등록할 개체 비율 |
| `min_images_per_id` | 4 | 이보다 적은 개체는 제외 |
| `far_targets` | `[0.01, 0.001]` | TAR 을 보고할 FAR 목표 |
| `val_bootstrap` | 500 | 개체 부트스트랩 횟수. `0` 이면 구간을 내지 않습니다 |
| `batch_size` | 32 | 추출 배치 |

### 출력 예시

```
[val] heellostreetcat-individuals: 개체 61 (등록 43 / 미등록 18) · gallery 1342장 · query 1437장
[val] mAP 52.7%  [44.3 – 60.4] · Rank-1 80.4%  [70.0 – 88.0] · Rank-5 90.0%
[val] AUC 73.9% · EER 31.7%
[val] FAR 1% → 임계값 0.676 · TAR 11.2%  [5.4 – 19.3]
[val] FAR 0.1% → 임계값 0.752 · TAR 3.5%
```

- `[ ]` 는 **개체 단위 부트스트랩 95% 구간**입니다. 갤러리는 고정하고 query 개체만 다시 뽑으며,
  등록/미등록을 따로 층화합니다(평평하게 뽑으면 개체가 적은 쪽이 draw 에서 통째로 빠집니다).
- **구간 폭이 곧 이 평가 세트의 해상도입니다.** 위 예에서 mAP 구간이 ±8%p 이므로,
  두 체크포인트의 mAP 가 2%p 차이면 "구분할 수 없다"가 정답입니다.
- `AUC` / `EER` 은 임계값을 하나로 정하지 않고 genuine·impostor 분포가 얼마나 겹치는지 보는 지표입니다.
  EER 이 30% 대면 임계값을 어디에 두든 오수락·오거절 중 하나는 크게 납니다.
- 위 예에서 **Rank-1 80% 인데 TAR 11%** 입니다. 순위는 잘 매기지만 임계값 기반 수락/거절은
  이 도메인에서 사실상 작동하지 않는다는 뜻입니다. 두 수치를 같이 보고해야 합니다.

### 두 체크포인트를 비교할 때

`val` 을 각각 돌려 구간이 겹치는지 보는 것으로 충분한 경우가 많지만, 구간이 겹치더라도
**같은 query 로 두 모델을 동시에 채점하면**(대응표본) 세트 난이도가 상쇄되어 훨씬 좁게 잽니다.
그 방식이 필요하면 `dev/notes/2026-08-27-leakage-check/paired_eval.py` 를 참고하세요.

### 신뢰할 수 있는 평가 세트의 조건

- **개체 수가 유효 표본입니다.** 이미지가 아무리 많아도 개체가 5마리면 표본은 5입니다.
- 미등록 개체가 있어야 FAR 이 의미를 갖습니다. `openset_known_ratio` 를 1.0 에 가깝게 두지 마세요.
- FAR 1% 를 신뢰하려면 임포스터 시행이 수천 건은 되어야 합니다(NIST 의 30 규칙 기준,
  오류 30건이 관측되어야 ±30% 안에 들어옵니다). 임포스터가 1,000건 대면 FAR 1% 추정은
  상위 10여 건에 걸려 있으니 그 점을 함께 밝히세요.
- **학습에 쓴 데이터셋으로 `val` 을 돌리면 지표가 부풀려집니다.** 교차 검증의 의미는
  "이 모델이 본 적 없는 개체·도메인" 에 있습니다.
