# Lumipet Re-ID System

Hello Street Cat 프로젝트의 고양이 개체 식별(Re-Identification) 프로세스를 자동화하고 가속화하기 위한 통합 모듈형 솔루션입니다. 본 프로젝트는 딥러닝 기반 객체 검출/추적 모델과 동물 전용 임베딩 추출 모델을 유기적으로 연합하여 고유 개체를 정밀하게 판별합니다.

---

## 1. 주요 목표 (Project Goals)

- **정밀한 개체 식별 정확도 (High Accuracy)**:
  - 고양이 얼굴 및 바디 영역에 특화된 `BVRA/MegaDescriptor`(Swin-L) 동물 전용 Foundation Model을 연동하여 미세한 자세, 조명, 각도 변화에도 강건한 고양이 매칭 정확도를 보장합니다.
- **실시간 스트리밍 추론 (Real-time Efficiency)**:
  - 무거운 특징 추출 모델의 연산 병목을 극대화하여 해결하기 위해, 탐지(YOLOv8) 및 추적(ByteTrack) 연산을 기반으로 한 **상태 제어형 스마트 캐싱 시스템**을 도입하여 높은 FPS 성능을 제공합니다.
- **높은 모듈성 및 유연성 (Extensibility & Clean Architecture)**:
  - 컴포넌트들이 결합도가 낮은 인터페이스로 느슨하게 연결되어 있어, 검출기(Detector), 추출기(Extractor), 매처(Matcher) 등의 모듈을 소스 코드 수정 없이 환경설정(`config.yaml`) 정의만으로 손쉽게 교체할 수 있습니다.

---

## 2. Re-ID 프로세스 흐름 (Pipeline Process)

본 프로젝트의 추론 루프는 다음과 같은 단계로 프레임을 분석하여 개체를 판단합니다.

```mermaid
flowchart TD
    A[입력 프레임 / 스트림] --> B[YOLOv8 검출 & ByteTrack 객체 추적]
    B --> C{유효한 Track ID가 존재하는가?}
    
    C -- 아니오 --> D[Unknown 매칭 및 프레임 전달]
    C -- 예 --> E[ImageQualityFilter: 해상도 & 선명도 필터링]
    
    E -- 통과 실패 (블러/초소형) --> F[이전 캐시 결과 적용 또는 Unknown 임시 판정]
    E -- 통과 성공 --> G{TrackState: should_match 검증?}
    
    G -- 아니오 (캐시 유지 상태) --> H[기존 매칭 결과 & 누적 Mean Embedding 즉시 반환]
    G -- 예 (캐시 만료 / Unknown 상태) --> I[특징 추출기: MegaDescriptor]
    
    I --> J[신규 임베딩 및 유사도 기반 누적 Mean Embedding 연산]
    J --> K[FAISS / KNN 코사인 유사도 DB 검색]
    K --> L["TrackState 상태 머신 전이 (Unknown / Candidate / Locked)"]
    L --> M[TrackStateManager LRU 큐 갱신 및 캐시 등록]
    
    H --> N[결과 렌더러: 화면 오버레이 출력 및 비디오 저장]
    F --> N
    M --> N
    D --> N
```

---

## 3. 디렉토리 구조 및 설계 특징 (Project Structure)

### 디렉토리 구조
```text
lumipet/
├── cfg/
│   └── default.yaml      # 기본 설정 정의 파일
├── core/
│   ├── config.py         # YAML 로딩 및 CLI 오버라이드가 결합된 중앙 Config
│   ├── filters.py        # Laplacian 변동성 및 해상도 기반 ImageQualityFilter
│   ├── preprocess.py     # OpenCV moments 정렬 및 다중 스케일 크롭 연산 모듈
│   ├── tracker.py        # 동적 상태 머신(TrackState) 및 LRU 캐시(TrackStateManager)
│   └── types.py          # BBox, MatchResult, Results 등 데이터 전송 DTO 정의
├── data/
│   ├── loader.py         # 갤러리/쿼리 데이터 세트 적재 로더
│   └── transforms.py     # 이미지 전처리 파이프라인
├── engine/
│   ├── model.py          # 모델 추상화 기반 BaseModel (Strategy 패턴)
│   ├── predictor.py      # 실시간 스트림 처리 루프 관리 BasePredictor (Template Method 패턴)
│   ├── trainer.py        # 프로젝션 레이어 학습 루프 관리 BaseTrainer
│   └── validator.py      # 정확도 지표 검증 관리 BaseValidator
├── models/
│   ├── extractor/        # MegaDescriptor 임베딩 추출 모델 어댑터
│   ├── matcher/          # FAISS / KNN 코사인 유사도 매칭 알고리즘
│   ├── yolo/             # YOLOv8 탐지기 및 ByteTrack 추적 인터페이스
│   └── reid/             # 파이프라인 통합 ReIdModel 및 ReIdPredictor
├── stream/
│   ├── input.py          # 입력 미디어(웹캠, 비디오 파일, 디렉터리) 로더
│   └── overlay.py        # 추론 결과 시각화 오버레이 렌더러
├── utils/
│   ├── checks.py         # CUDA 환경 및 하드웨어 디바이스 확인 유틸
│   ├── hashing.py        # 이미지 중복 방지 검증용 MD5 해시 생성 모듈
│   └── profiler.py       # 모듈 구간별 소요 시간 측정용 프로파일러
├── api.py                # 단일 진입점 파사드 ReID (from lumipet import ReID)
├── container.py          # 의존성 주입 빌더 (검출기/추출기/매처 생성 위임)
└── cli.py                # 패키지 CLI 진입점 및 인자 파싱 · 출력 렌더링
```

### 설계 특징
- **추상화 기반 상속 구조 (Template Method & Strategy)**: 모든 Predictor와 Model은 [BasePredictor](lumipet/engine/predictor.py)와 [BaseModel](lumipet/engine/model.py)을 상속받아 통일된 데이터 흐름 인터페이스를 준수합니다. 이를 통해 새로운 검출 알고리즘이나 하드웨어 연동 시 유연한 확장이 가능합니다.
- **컨테이너화 설계 (`lumipet/container.py`)**: 의존성 주입 패턴(Dependency Injection)을 따라 구체적인 객체(Faiss vs KNN, 검출기/추출기 백본) 생성을 중앙 빌더 함수에 위임하여 부품 교체 방식을 보장합니다.
- **분권형 트랙 상태 관리**: 각 고양이의 실시간 임베딩 이력 및 상태 머신 전이(Hysteresis)는 개별 [TrackState](lumipet/core/tracker.py)에 완전히 캡슐화되어 있어, 코드가 선언적이고 간결합니다.
- **SQLite 기반 영구 저장 매체**: 기존 NumPy `.npz` 방식에서 **SQLite 데이터베이스** 구조로 마이그레이션하여 이미지 파일 MD5 해시 기반 중복 등록을 원천 차단하고, 대용량 데이터를 단일 트랜잭션으로 빠르게 처리하는 배치 등록(Batch Registration)을 지원합니다.

---

## 4. 환경 설정 및 설치 (Installation)

본 프로젝트는 설치성 편의와 패키징 배포를 위해 `setuptools` 기반의 `pyproject.toml` 설정을 지원합니다.

### 패키지 빌드 및 설치
```bash
# 가상 환경 생성 및 활성화
python3 -m venv .venv
source .venv/bin/activate

# 추론·등록 (predict / register / list / migrate / export)
# ONNX Runtime GPU 런타임이 기본 포함됩니다.
pip install -e .

# 학습(lumipet train)까지 필요한 경우 — wildlife-tools(ArcFace) 추가
pip install -e ".[train]"

# 테스트 실행까지 필요한 경우
pip install -e ".[train,dev]"
```

> `train` 의존성을 분리한 이유는 `wildlife-tools`가 git 저장소 의존성이라 설치가 무겁고 느리기 때문입니다.
> 추론만 하는 배포 환경에서는 설치하지 않아도 동작합니다.

---

## 5. 실행 방법 (CLI Usage)

개발자 모드로 설치가 완료되면, CLI 인터페이스인 `lumipet` 명령어를 통해 실행할 수 있습니다. 진입점은 `lumipet/cli.py`에 바인딩되어 동작합니다.

### 1. 고양이 특징 등록 및 DB 구축 (register)
지정한 등록 폴더(`datasets/개체명/*.jpg`) 내의 이미지에서 고양이들의 특징 벡터를 추출하여 SQLite 데이터베이스(`embeddings/db.db`)에 배치 등록합니다. 이 과정에서 이미지 파일의 MD5 해시를 계산하여 이미 등록된 중복 이미지는 자동으로 건너뜁니다.
```bash
lumipet register source=./datasets/heellostreetcat-individuals
```
*(단일 이미지 파일 등록 시: `lumipet register source=이미지경로 label=고양이이름`)*

### 2. 실시간 비디오 / 웹캠 추론 및 매칭 (predict)
지정한 비디오 소스 또는 웹캠을 구동하고 화면상에 검출 결과를 실시간 시각화 렌더링합니다.
```bash
# 실시간 웹캠 추론 (0번 카메라)
lumipet predict source=0

# 비디오 파일 기반 추론
lumipet predict source=./video.mp4
```

### 3. 등록 고양이 정보 조회 및 삭제 (list, delete)
데이터베이스에 적재된 고양이 개체 목록과 개수 통계를 조회하거나 특정 개체의 데이터를 삭제합니다.
```bash
# 등록된 개체 목록 조회
lumipet list

# 특정 개체(나비) 데이터 DB에서 삭제
lumipet delete label=Nabi
```

### 4. 특징 추출 모델 교체 및 마이그레이션 (migrate)
백본 모델이나 학습 가중치를 교체한 경우, DB에 기록된 원본 이미지 파일 경로를 따라 현재 활성화된 모델로 피처(임베딩)를 일괄 재추출하여 데이터베이스 정보를 갱신합니다.
```bash
lumipet migrate
```

### 5. 가속 모델 파일 내보내기 (export)
현재 특징 추출기 백본 모델을 ONNX Runtime에서 구동 가능한 최적화 파일 포맷으로 내보냅니다.
```bash
lumipet export
```

### 6. 검증 모드 (val) 및 파인튜닝 학습 (train)
```bash
# 정확도 검증 지표 산출
lumipet val source=./datasets/heellostreetcat-individuals

# Projection Layer 훈련 실행
lumipet train source=./datasets/heellostreetcat-individuals epochs=10
```

---

## 6. 실행 방법 (Python API)

CLI와 **같은 경로**를 타는 단일 진입점 파사드 `ReID`를 제공합니다. 노트북·스크립트에서 쓰거나
CLI로 쓰거나 동작이 갈라지지 않습니다.

```python
from lumipet import ReID

reid = ReID()                      # config.yaml 이 있으면 그것, 없으면 lumipet/cfg/default.yaml
reid = ReID(device="cpu", k=3)     # 키워드로 설정을 덮어쓴다
reid = ReID("experiments/a.yaml")  # 다른 설정 파일로 시작
```

**설정은 인스턴스가 소유합니다.** 설정이 다른 인스턴스를 여럿 만들어도 서로 간섭하지 않으므로
실험을 나란히 돌릴 수 있습니다. 없는 설정 키를 주면 오타를 조용히 삼키지 않고 `TypeError`로 실패합니다.

```python
a = ReID(epochs=20)
b = ReID(epochs=5)
a.cfg.epochs, b.cfg.epochs      # (20, 5)

ReID(arcface_margn=0.0)         # TypeError: unexpected setting 'arcface_margn'
```

### 1. 등록 · 조회 · 삭제

DB만 다루는 호출은 **특징 추출 모델을 올리지 않습니다.** 조회가 가볍습니다.

```python
reid = ReID(db_path="embeddings/db.db")

reid.register(source="./datasets/heellostreetcat-individuals")
reid.register(source="./photos/nabi_01.jpg", label="Nabi")

for row in reid.identities():
    print(row.label, row.embedding_count, row.profile.status_level)

report = reid.inspect("Nabi")     # SuitabilityReport
print(report.total_score, report.recommendations)

reid.delete("Nabi")               # 삭제한 임베딩 수를 반환
```

### 2. 추론

```python
reid = ReID()

reid.predict(0)                   # 웹캠
reid.predict("./video.mp4")       # 비디오 파일
reid.predict()                    # 생략하면 cfg.source 를 사용
```

### 3. 학습 · 검증 · 내보내기

```python
config = {
    "name":           "ci_ep20",
    "dataset_path":   "datasets/cat_individuals_dataset",
    "epochs":         20,
    "lr":             5e-5,
    "arcface_margin": 0.5,
    "arcface_scale":  9.0,
    "augment":        "medium",
}

metrics = ReID(**config).train()          # 결과 지표 dict
print(metrics)

ReID(dataset_path="datasets/...").val()   # 검증 지표 dict
ReID().export("weights/extractor.onnx")   # 내보낸 경로를 반환
ReID().migrate()                          # 현재 모델로 DB 임베딩 재생성
```

### 4. 부품에 직접 접근

필요하면 파이프라인 부품을 그대로 꺼내 쓸 수 있습니다. **처음 접근할 때만 생성**됩니다.

```python
reid = ReID()
reid.detector      # YoloModel
reid.extractor     # MegaDesExtractorModel
reid.matcher       # FaissMatcher | KnnMatcher
reid.pipeline      # ReIdModel
reid.store         # EmbeddingStore
```

---

## 7. 주요 세부 설정 설명 (`config.yaml`)

`config.yaml`(전체 키와 기본값은 [lumipet/cfg/default.yaml](lumipet/cfg/default.yaml) 참고)을 수정하여 알고리즘 및 가속 엔진 동작을 세부 조율할 수 있습니다.

| 설정 항목 | 기본값 | 설명 |
|---|---|---|
| **extractor_weights** | `"weights/mega_descriptor.pth"` | 확장자가 백엔드를 정한다. `.pth`=PyTorch, `.onnx`=ONNX(추론 전용, train/export 불가) |
| **detector_weights** | `"weights/yolo26n.pt"` | YOLOv8 검출기 모델 가중치 파일 경로 |
| **extractor_weights** | `"weights/mega_descriptor.pth"` | 특징 추출기 모델 가중치 파일 경로 |
| **db_path** | `"embeddings/cream_heroes_fine_07.db"` | SQLite 데이터베이스 저장 경로 |
| **extractor_type** | `"mega_descriptor"` | 백본 종류 라벨 (ONNX 메타데이터 기록용, 동작 분기 없음) |
| **matcher_type** | `"faiss"` | 유사도 검색기 유형 (`faiss` 또는 `knn`) |
| **threshold** | `0.2` | 매칭 수락 코사인 유사도 한계 임계치 |
| **k** | `3` | FAISS KNN Top-K 매칭 이웃 개수 |
| **use_weighted_mean** | `True` | 누적 임베딩 시 선명도 및 면적 기반 가중치 반영 여부 |
| **use_multi_scale_crop**| `False` | 다중 스케일 크롭 사용 여부 |
| **use_alignment** | `False` | Moments 기반 이미지 회전 정렬 사용 여부 |
| **threshold_candidate**| `0.70` | 후보군 판정 최소 유사도 |
| **threshold_lock** | `0.85` | 신원 판정 락(Lock) 최소 유사도 |
| **threshold_hysteresis**| `0.55` | 락 해제 한계 유사도 (이하 낙하시 Unknown 강등) |
| **candidate_interval** | `20` | 후보군 상태에서의 추가 검증/재매칭 프레임 주기 |
| **lock_interval** | `60` | 락 상태에서의 재검증 프레임 주기 |
| **min_bbox_width / height**| `32` | 특징 추출을 허용할 바운딩 박스 최소 가로/세로 픽셀값 |
| **blur_threshold** | `10.0` | Laplacian 분산 기반의 흔들림(Blur) 감쇄 수치 |
| **device** | `"cuda"` | 추론 기기 선택 (`cuda` 또는 `cpu`) |

---

## 8. NAS 감시 서비스 (`lumipet-nas`)

NAS 폴더를 주기적으로 스캔해 lumipet 을 자동 실행합니다.

| 트리거 | 동작 |
|---|---|
| `cat-reid/registry/<고양이>/<사진>` 추가·삭제·변경·이동 | 임베딩 DB 동기화 (`cascade` 기본 / `no_action`) |
| `cam-clips/<카메라>/**/<영상>` 추가 | `predict` → 결과를 `cat-reid/results/` 에 같은 트리로 저장 |

결과물 (영상 1개당):

```text
results/CAM_01/2026-11-01/20261101_185311.mp4            # 박스를 그린 영상
                         /20261101_185311.csv            # 트랙(개체) 요약
                         /20261101_185311_frames.csv     # 프레임·박스 상세
                         /20261101_185311_timeline.txt   # 사람이 읽는 요약: 개체별 영상 내 구간
                         /20261101_185311_meta.json      # 실행 정보 (마지막에 기록 = 완료 표시)
```

### 설치

```bash
pip install -e ".[nas]"
```

### 설정

NAS 주소 · 마운트 경로 · 처리할 카메라 폴더처럼 **환경마다 다른 값은 `.env`** 에 둡니다 (gitignore 대상).
비어 있으면 어떤 키가 필요한지 알려주고 시작하지 않습니다.

```bash
cp .env.example .env   # 실제 값으로 수정
```

환경과 무관한 기본값은 `lumipet_nas/cfg/default.yaml` 입니다.

- 개별 값: `.env` 또는 환경변수 `LUMIPET_NAS_<섹션>__<키>` (예시: `.env.example`)
- 여러 값: `LUMIPET_NAS_CONFIG=my.yaml` — 기본 YAML 위에 겹칩니다 (바꿀 키만 적으면 됨)
- 모델·임계값은 lumipet 의 `config.yaml` 을 그대로 씁니다. 결과 영상 코덱은 `output.fourcc`

| 키 | 기본값 | 설명 |
|---|---|---|
| `clips.include` / `exclude` | (`.env` 필수) / `[]` | 처리할 영상 경로 패턴 (`clips_dir` 기준) |
| `clips.name_patterns` | 날짜·시간 정규식 2종 | 결과 파일명(`YYYYmmdd_HHMMSS`)을 만들 때 사용. 실패 시 수정 시각 |
| `registry.sync_policy` | `cascade` | `no_action` 이면 사진이 지워져도 DB 유지 |
| `registry.max_delete_ratio` | `0.3` | 한 번에 이 비율 넘게 지워지면 삭제 보류 (`once --force-delete` 로 반영) |
| `scan.interval_s` / `stable_s` | `15` / `10` | 스캔 주기 / 크기·수정 시각이 이만큼 그대로여야 처리 |
| `lumipet.require_gpu` | `true` | GPU 가 없으면 시작하지 않음 |
| `output.fourcc` | `mp4v` | 결과 영상 코덱 |

임베딩 DB 는 로컬(`embeddings/<가중치명>.db`)에 쓰고, 바뀔 때마다 NAS `cat-reid/embeddings/` 에 원자적으로 복사합니다.

### 명령

```bash
lumipet-nas once        # 한 사이클만 (새 파일은 안정화 때문에 두 번째 실행부터 처리)
lumipet-nas status      # 영상 처리 현황, failed 목록
lumipet-nas retry       # failed 를 다시 대기열로
lumipet-nas reprocess "P4_*/2026-11-02/*"   # 처리한 영상을 다시 분석 (결과는 같은 이름으로 덮어씀), 전체는 --all
lumipet-nas run         # 상시 실행
```

설정(`config.yaml` 의 임계값 · matcher 등)만 바꿔 다시 분석하려면: 설정 수정 → 실행 중인 서비스 재시작 → `reprocess`.
`_meta.json` 의 `matcher` · `thresholds` 로 바꾸기 전후를 비교할 수 있습니다.

### 상시 실행 (systemd)

```bash
sudo cp lumipet_nas/deploy/lumipet-nas.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now lumipet-nas
journalctl -u lumipet-nas -f
```
