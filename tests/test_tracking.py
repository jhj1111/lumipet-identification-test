import sys
import tempfile
import os
import numpy as np
from unittest.mock import patch
from lumipet.core.config import Config

def test_config_properties():
    config = Config()
    # Assert default tracking and dev properties exist
    assert hasattr(config, "dev")
    assert hasattr(config, "tracker")
    assert hasattr(config, "fp16")
    assert config.dev is False
    assert config.tracker == "cfg/trackers/fasttrack.yaml"
    assert config.fp16 is True
    
    # Assert Re-ID specific thresholds and intervals
    assert config.threshold_candidate == 0.70
    assert config.threshold_lock == 0.85
    assert config.threshold_hysteresis == 0.55
    assert config.candidate_interval == 20
    assert config.lock_interval == 60
    
    # Assert quality filters
    assert config.min_bbox_width == 32
    assert config.min_bbox_height == 32
    assert config.blur_threshold == 10.0

def test_config_cli_overrides():
    test_args = ["predict", "dev=False", "tracker=botsort.yaml"]
    with patch.object(sys, "argv", ["cli.py"] + test_args):
        config = Config.load(yaml_path=None)
        assert config.dev is False
        assert config.tracker == "botsort.yaml"

def test_config_yaml_loading():
    yaml_content = """
dev: False
tracker: "test_tracker.yaml"
"""
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".yaml") as f:
        f.write(yaml_content)
        temp_path = f.name
        
    try:
        with patch.object(sys, "argv", ["cli.py"]):
            config = Config.load(yaml_path=temp_path)
            assert config.dev is False
            assert config.tracker == "test_tracker.yaml"
    finally:
        os.remove(temp_path)

def test_bbox_track_id():
    from lumipet.core.types import BBox
    box = BBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0, track_id=42)
    assert box.track_id == 42

def test_yolo_predictor_tracking():
    from unittest.mock import MagicMock
    from lumipet.models.yolo.detect.predict import YoloPredictor
    from lumipet.core.config import Config
    
    dummy_img_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # 1. 스트림 소스(영상·웹캠)에서는 추적을 쓴다
    cfg = Config()
    cfg.tracker = "bytetrack.yaml"
    cfg.conf = 0.25
    cfg.iou = 0.7
    cfg.yolo_fp16 = False
    cfg.fp16 = False
    
    predictor = YoloPredictor(cfg)
    mock_model = MagicMock()
    # Mock model.track call return value structure
    mock_box = MagicMock()
    mock_box.xyxy = [MagicMock(cpu=MagicMock(return_value=MagicMock(numpy=MagicMock(return_value=[1.0, 2.0, 3.0, 4.0]))))]
    mock_box.conf = [0.9]
    mock_box.cls = np.array([15])
    mock_box.id = np.array([42])
    
    mock_result = MagicMock()
    mock_result.orig_img = dummy_img_frame
    mock_result.path = "dummy_path"
    mock_result.boxes = [mock_box]
    
    mock_model.track.return_value = [mock_result]
    predictor.setup_model(mock_model)
    predictor.streaming = True

    # predict() 는 소스 종류로 streaming 을 정하므로, 스트림 상황은 프레임 단위 경로로 재현한다
    results = predictor.predict_once(dummy_img_frame)
    
    from lumipet.utils import get_cfg_path
    expected_tracker = str(get_cfg_path("bytetrack.yaml"))
    
    mock_model.track.assert_called_once_with(
        dummy_img_frame,
        conf=0.25,
        iou=0.7,
        persist=True,
        tracker=expected_tracker,
        device=predictor.device,
        quantize='fp32',
        verbose=False
    )
    assert len(results.boxes) == 1
    assert results.boxes[0].track_id == 42
    
    # 2. 정지 이미지·픽셀 배열(등록·이미지 분석)에서는 순수 검출을 쓴다
    mock_model_no_track = MagicMock()
    # Mock model call return value structure
    mock_box_no_track = MagicMock()
    mock_box_no_track.xyxy = [MagicMock(cpu=MagicMock(return_value=MagicMock(numpy=MagicMock(return_value=[1.0, 2.0, 3.0, 4.0]))))]
    mock_box_no_track.conf = [0.9]
    mock_box_no_track.cls = np.array([15])
    mock_box_no_track.id = None
    
    mock_result_no_track = MagicMock()
    mock_result_no_track.orig_img = dummy_img_frame
    mock_result_no_track.path = "dummy_path"
    mock_result_no_track.boxes = [mock_box_no_track]
    
    mock_model_no_track.return_value = [mock_result_no_track]
    
    predictor_no_track = YoloPredictor(cfg)
    predictor_no_track.setup_model(mock_model_no_track)
    results_no_track = predictor_no_track(dummy_img_frame)
    
    # ultralytics 에서 half 는 deprecated 되어 quantize 로 통일했다 (추적 경로와 동일)
    mock_model_no_track.assert_called_once_with(
        dummy_img_frame,
        conf=0.25,
        iou=0.7,
        device=predictor_no_track.device,
        quantize='fp32',
        verbose=False
    )
    assert len(results_no_track.boxes) == 1
    assert results_no_track.boxes[0].track_id is None


def test_track_state_manager():
    from lumipet.core.tracker import TrackStateManager
    from lumipet.core.types import MatchResult
    import numpy as np

    TH = (0.70, 0.85, 0.55)
    manager = TrackStateManager(max_tracks=2, vote_window=5)
    emb1 = np.ones(512)

    # 1. 갱신과 히트. 반환 임베딩은 마지막 프레임 임베딩 그대로다 (평균이 아니다)
    manager.update_track(1, emb1, MatchResult(cat_id="Nabi", similarity=0.85), *TH)
    cached = manager.get_match(1)
    assert cached is not None
    assert np.allclose(cached[0], emb1)
    assert cached[1].cat_id == "Nabi"

    # 2. 미스
    assert manager.get_match(99) is None

    # 3~4. 용량이 찬 상태에서 기존 트랙을 갱신해도 축출되지 않는다
    emb2 = np.ones(512) * 2
    manager.update_track(2, emb2, MatchResult(cat_id="Mimi", similarity=0.85), *TH)
    manager.update_track(2, emb2 * 1.5, MatchResult(cat_id="Mimi", similarity=0.85), *TH)
    assert manager.get_match(1) is not None   # 트랙 1 접근 → 최근 사용으로 이동
    assert len(manager.tracks) == 2

    # 트랙 3 추가 → 가장 오래 안 쓴 트랙 2가 축출된다
    emb3 = np.ones(512) * 3
    manager.update_track(3, emb3, MatchResult(cat_id="Coco", similarity=0.85), *TH)
    assert manager.get_match(2) is None
    assert manager.get_match(1) is not None
    assert manager.get_match(3) is not None

    # 5. 투표 창은 상한을 넘지 않는다
    state = manager.tracks[1]
    for _ in range(20):
        state.record_match(np.ones(512), MatchResult(cat_id="Nabi", similarity=0.85), *TH)
    assert len(state.votes) == 5


def test_reid_predictor_caching():
    from lumipet.models.reid.predict import ReIdPredictor
    from lumipet.core.types import Results, BBox, MatchResult
    from lumipet.core.config import Config
    from unittest.mock import MagicMock

    # Mock dependencies
    detector = MagicMock()
    extractor = MagicMock()
    matcher = MagicMock()

    # Configure mock database loading
    extractor.store.get_all.return_value = (np.array([]), [])
    extractor.cfg.imgsz = 384

    # Define config
    cfg = Config()
    cfg.track = True
    cfg.blur_threshold = 0.0

    # 1. Instantiate predictor
    predictor = ReIdPredictor(detector, extractor, matcher, cfg)
    # Predictor calls extractor.predict once during __init__ to find extractor_dim
    init_calls = extractor.predict.call_count

    # 1st Frame: detector returns box with track_id=5
    box = BBox(x1=0, y1=0, x2=100, y2=100, track_id=5)
    orig_img = np.zeros((200, 200, 3), dtype=np.uint8)
    results_frame1 = Results(orig_img=orig_img, path="", boxes=[box])
    detector.predict.return_value = results_frame1

    # Mock extractor and matcher output
    extractor.predict.return_value = np.ones(512)
    extractor.predict_batch = MagicMock(side_effect=lambda crops: np.ones((len(crops), 512)))
    matcher.match.return_value = MatchResult(cat_id="Nabi", similarity=0.95)

    # Run 1st inference (cache miss)
    res1 = predictor.inference(orig_img)
    assert extractor.predict_batch.call_count == 1
    assert matcher.match.call_count == 1
    assert res1.match_results[0].cat_id == "Nabi"

    # 2nd Frame: detector returns same track_id=5
    box2 = BBox(x1=10, y1=10, x2=110, y2=110, track_id=5)
    results_frame2 = Results(orig_img=orig_img, path="", boxes=[box2])
    detector.predict.return_value = results_frame2

    # Run 2nd inference (cache hit)
    res2 = predictor.inference(orig_img)
    # Call count should still be 1 (skipped on 2nd run due to cache hit)
    assert extractor.predict_batch.call_count == 1
    assert matcher.match.call_count == 1
    assert res2.match_results[0].cat_id == "Nabi"

    # 3. Test caching reset
    predictor.reset()
    res3 = predictor.inference(orig_img)
    # Call count should increase (since cache was cleared)
    assert extractor.predict_batch.call_count == 2
    assert matcher.match.call_count == 2


    # 4. Test index alignment when crop size is zero (e.g. empty box)
    empty_box = BBox(x1=0, y1=0, x2=0, y2=0, track_id=12) # crop size 0
    results_empty = Results(orig_img=orig_img, path="", boxes=[empty_box])
    detector.predict.return_value = results_empty
    
    res_empty = predictor.inference(orig_img)
    assert len(res_empty.boxes) == 1
    assert len(res_empty.match_results) == 1
    assert res_empty.match_results[0].cat_id == "Unknown"
    assert res_empty.match_results[0].similarity == 0.0


def test_renderer_modes():
    from lumipet.stream.overlay import Renderer
    from lumipet.core.types import Results, BBox, MatchResult
    from unittest.mock import patch, ANY
    import numpy as np

    orig_img = np.zeros((100, 100, 3), dtype=np.uint8)
    box = BBox(x1=0, y1=0, x2=50, y2=50, track_id=7)
    match = MatchResult(cat_id="Nabi", similarity=0.92)
    results = Results(orig_img=orig_img, path="", boxes=[box], match_results=[match])

    # 1. Dev mode: should show ID and similarity
    renderer_dev = Renderer(dev=True)
    with patch("cv2.putText") as mock_put_text, \
         patch("cv2.rectangle"), \
         patch("cv2.getTextSize", return_value=((10, 10), 5)):
        renderer_dev.draw(results)
        mock_put_text.assert_called_with(
            ANY, "ID:7 Nabi 0.92", ANY, ANY, ANY, (0, 0, 0), 2
        )

    # 2. Service mode: should show name only
    renderer_prod = Renderer(dev=False)
    with patch("cv2.putText") as mock_put_text, \
         patch("cv2.rectangle"), \
         patch("cv2.getTextSize", return_value=((10, 10), 5)):
        renderer_prod.draw(results)
        mock_put_text.assert_called_with(
            ANY, "Nabi", ANY, ANY, ANY, (0, 0, 0), 2
        )


def test_quality_filtering():
    import numpy as np
    from lumipet.models.reid.predict import ReIdPredictor
    from lumipet.core.types import Results, BBox
    from lumipet.core.config import Config
    from unittest.mock import MagicMock
    
    # Mock dependencies
    detector = MagicMock()
    extractor = MagicMock()
    matcher = MagicMock()
    
    extractor.store.get_all.return_value = (np.array([]), [])
    extractor.cfg.imgsz = 384
    extractor.predict.return_value = np.ones(512)
    
    cfg = Config()
    cfg.track = True
    cfg.min_bbox_width = 30
    cfg.min_bbox_height = 30
    cfg.blur_threshold = 5.0
    
    predictor = ReIdPredictor(detector, extractor, matcher, cfg)
    
    # Test 1: Tiny box size filter (20x20)
    box = BBox(x1=0, y1=0, x2=20, y2=20, track_id=8)
    orig_img = np.zeros((100, 100, 3), dtype=np.uint8)
    results = Results(orig_img=orig_img, path="", boxes=[box])
    detector.predict.return_value = results
    
    res = predictor.inference(orig_img)
    assert res.match_results[0].cat_id == "Unknown"
    assert res.match_results[0].similarity == 0.0
    assert extractor.predict.call_count == 1 # only init call
    
    # Test 2: Blurry box (Laplacian var ~ 0)
    blurry_box = BBox(x1=0, y1=0, x2=50, y2=50, track_id=9)
    results_blur = Results(orig_img=orig_img, path="", boxes=[blurry_box])
    detector.predict.return_value = results_blur
    
    res_blur = predictor.inference(orig_img)
    assert res_blur.match_results[0].cat_id == "Unknown"
    assert res_blur.match_results[0].similarity == 0.0
    assert extractor.predict.call_count == 1

def test_state_machine_transitions():
    """승격은 지속된 근거를 요구한다.

    update_state 가 보는 값은 단일 프레임 유사도가 아니라 투표 창의 융합값이다.
    그래서 낮은 값이 창에 남아 있는 동안은 좋은 프레임 하나로 승격되지 않고,
    그 값이 창에서 밀려나야 올라간다. 단일 프레임 노이즈로 Lock 이 튀는 것을 막는다.
    """
    from lumipet.models.reid.predict import ReIdPredictor
    from lumipet.core.types import Results, BBox, MatchResult
    from lumipet.core.config import Config
    from unittest.mock import MagicMock
    import numpy as np

    detector, extractor, matcher = MagicMock(), MagicMock(), MagicMock()
    extractor.store.get_all.return_value = (np.array([]), [])
    extractor.cfg.imgsz = 384
    extractor.predict.return_value = np.ones(512)
    extractor.predict_batch = MagicMock(side_effect=lambda crops: np.ones((len(crops), 512)))

    cfg = Config()
    cfg.threshold_candidate = 0.70
    cfg.threshold_lock = 0.85
    cfg.threshold_hysteresis = 0.55
    cfg.candidate_interval = 1      # 매 프레임 재매칭하여 융합만 관찰한다
    cfg.lock_interval = 1
    cfg.unknown_interval = 1
    cfg.vote_window = 5
    cfg.blur_threshold = 0.0        # 품질 필터 비활성

    predictor = ReIdPredictor(detector, extractor, matcher, cfg)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    box = BBox(x1=0, y1=0, x2=50, y2=50, track_id=12)
    detector.predict.return_value = Results(orig_img=img, path="", boxes=[box])

    def step(sim):
        matcher.match.return_value = MatchResult(cat_id="Nabi", similarity=sim)
        predictor.inference(img)
        return predictor.track_state_manager.tracks[12]

    # 창: [0.40]  융합 0.400 -> 임계값 미만
    assert step(0.40).state == "Unknown"

    # 창: [0.40, 0.90]  융합 0.650 -> 0.90 한 번으로는 Candidate 가 되지 않는다
    assert step(0.90).state == "Unknown"

    # 창: [0.40, 0.90, 0.90]  융합 0.733 -> Candidate
    assert step(0.90).state == "Candidate"

    # 창이 [0.40, 0.90 x3] -> 0.775, [0.40, 0.90 x4] -> 0.800. 아직 Lock 아니다
    assert step(0.90).state == "Candidate"
    assert step(0.90).state == "Candidate"

    # 창 상한 5를 넘겨 0.40 이 밀려난다. [0.90 x5] 융합 0.900 -> Locked
    assert step(0.90).state == "Locked"


def test_candidate_interval_skips_matching():
    """Candidate 상태에서는 candidate_interval 만큼 매칭을 건너뛴다."""
    from lumipet.models.reid.predict import ReIdPredictor
    from lumipet.core.types import Results, BBox, MatchResult
    from lumipet.core.config import Config
    from unittest.mock import MagicMock
    import numpy as np

    detector, extractor, matcher = MagicMock(), MagicMock(), MagicMock()
    extractor.store.get_all.return_value = (np.array([]), [])
    extractor.cfg.imgsz = 384
    extractor.predict.return_value = np.ones(512)
    extractor.predict_batch = MagicMock(side_effect=lambda crops: np.ones((len(crops), 512)))

    cfg = Config()
    cfg.threshold_candidate = 0.70
    cfg.threshold_lock = 0.85
    cfg.candidate_interval = 3
    cfg.lock_interval = 5
    cfg.unknown_interval = 1
    cfg.blur_threshold = 0.0

    predictor = ReIdPredictor(detector, extractor, matcher, cfg)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    box = BBox(x1=0, y1=0, x2=50, y2=50, track_id=21)
    detector.predict.return_value = Results(orig_img=img, path="", boxes=[box])
    matcher.match.return_value = MatchResult(cat_id="Nabi", similarity=0.80)

    predictor.inference(img)                                    # 1회차: 매칭 -> Candidate
    assert predictor.track_state_manager.tracks[21].state == "Candidate"
    assert matcher.match.call_count == 1

    predictor.inference(img)                                    # 2회차: 캐시 히트
    predictor.inference(img)                                    # 3회차: 캐시 히트
    assert matcher.match.call_count == 1

    predictor.inference(img)                                    # 4회차: 간격 도달 -> 재매칭
    assert matcher.match.call_count == 2


def test_new_optimization_configs():
    from lumipet.core.config import Config
    cfg = Config()
    # Assert defaults
    assert hasattr(cfg, "k")
    assert cfg.k == 1
    assert cfg.vote_window == 5
    assert not hasattr(cfg, "use_weighted_mean")
    assert cfg.use_multi_scale_crop is False
    assert cfg.multi_scale_factors == [0.85, 1.0, 1.15]
    assert cfg.use_alignment is False
    assert cfg.alignment_method == "moments"
    assert cfg.use_onnx is False
    assert cfg.use_tensorrt is False

def test_preprocessing_functions():
    import numpy as np
    import cv2
    from lumipet.core.preprocess import align_crop, get_multi_scale_crops
    from lumipet.core.types import BBox
    
    # 1. Moments Alignment Test (Ensure no crash and output shape validity)
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(dummy_img, (30, 20), (70, 80), (255, 255, 255), -1) # Draw white box
    aligned = align_crop(dummy_img, method="moments")
    assert aligned.ndim == 3
    assert aligned.size > 0
    
    # 2. Multi-Scale Cropping Test
    bbox = BBox(x1=20, y1=20, x2=80, y2=80)
    crops = get_multi_scale_crops(dummy_img, bbox, [0.8, 1.0, 1.2])
    assert len(crops) == 3
    for crop in crops:
        assert crop.size > 0

def test_faiss_knn_voting():
    from lumipet.models.matcher.faiss import FaissMatcher
    import numpy as np
    
    # Instantiate config with k=3
    from lumipet.core.config import get_config
    cfg = get_config()
    cfg.k = 3
    
    matcher = FaissMatcher(threshold=0.6)
    matcher.cfg = cfg
    
    # Database: Top-1 is Mimi, but Top-2 and Top-3 are Nabi
    embeddings = np.array([
        [0.99, 0.0],  # Mimi (Top-1 similarity = 0.99)
        [0.98, 0.0],  # Nabi (Top-2 similarity = 0.98)
        [0.97, 0.0],  # Nabi (Top-3 similarity = 0.97)
        [0.0, 1.0],   # Other
        [0.0, 0.9]    # Other
    ], dtype=np.float32)
    
    labels = ["Mimi", "Nabi", "Nabi", "Other", "Other"]
    matcher.fit(embeddings, labels)
    
    # Query: [1.0, 0.0]
    query = np.array([1.0, 0.0], dtype=np.float32)
    res = matcher.match(query)
    
    # Under Top-1, this would be Mimi. Under K=3 Voting, this should be Nabi.
    assert res.cat_id == "Nabi"
    assert np.allclose(res.similarity, (0.98 + 0.97)/2.0)

def test_extractor_onnx_export():
    import os
    import tempfile
    import onnx
    from lumipet.core.config import get_config
    from lumipet.models.extractor.predict import ExtractorPredictor
    
    cfg = get_config()
    # Use a temporary file for export destination
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        temp_onnx_path = f.name
    
    try:
        # 목적지는 export() 인자로 직접 준다. cfg 의 가속 경로는 가중치 경로에서
        # 파생되는 읽기 전용 프로퍼티라 여기에 임시 경로를 꽂을 수 없다.
        from lumipet.container import build_extractor
        extractor = build_extractor(cfg)

        exported_file = extractor.export(temp_onnx_path)
        assert exported_file == temp_onnx_path
        assert os.path.exists(exported_file)
        
        # Load model and verify dynamic axes & metadata
        onnx_model = onnx.load(exported_file)
        
        # Assert inputs
        assert len(onnx_model.graph.input) == 1
        # Check metadata
        metadata_keys = [prop.key for prop in onnx_model.metadata_props]
        assert "imgsz" in metadata_keys
        assert "extractor_type" in metadata_keys
    finally:
        # 큰 모델은 가중치를 .onnx.data 사이드카로 분리해 내보낸다. 둘 다 지운다.
        for leftover in (temp_onnx_path, temp_onnx_path + ".data"):
            if os.path.exists(leftover):
                os.unlink(leftover)











def test_vote_fusion_sums_similarity():
    """라벨별 유사도 합이 큰 쪽이 이긴다. faiss 의 kNN voting 과 같은 규칙이다."""
    import pytest
    from lumipet.core.tracker import TrackState
    from lumipet.core.types import MatchResult

    state = TrackState(track_id=1, vote_window=5)
    state.votes.extend([
        MatchResult(cat_id="A", similarity=0.8),
        MatchResult(cat_id="A", similarity=0.8),
        MatchResult(cat_id="B", similarity=0.9),
    ])

    fused = state.fuse_votes()
    assert fused.cat_id == "A"                      # 1.6 > 0.9
    assert fused.similarity == pytest.approx(0.8)   # 해당 라벨의 평균
    assert fused.is_known is True


def test_vote_fusion_unknown_gate():
    """known 이 절반 미만이면 Unknown 이다. faiss 가 미달 라벨을 뭉개므로 투표시킬 수 없다."""
    from lumipet.core.tracker import TrackState
    from lumipet.core.types import MatchResult

    state = TrackState(track_id=1, vote_window=5)
    state.votes.extend([
        MatchResult(cat_id="A", similarity=0.9),
        MatchResult(cat_id="A", similarity=0.9),
        MatchResult(cat_id="Unknown", similarity=0.0, is_known=False),
        MatchResult(cat_id="Unknown", similarity=0.0, is_known=False),
        MatchResult(cat_id="Unknown", similarity=0.0, is_known=False),
    ])

    fused = state.fuse_votes()
    assert fused.cat_id == "Unknown"
    assert fused.is_known is False


def test_vote_fusion_tie_prefers_recent():
    """합계가 같으면 창에서 더 최근에 등장한 라벨을 택한다."""
    from lumipet.core.tracker import TrackState
    from lumipet.core.types import MatchResult

    state = TrackState(track_id=1, vote_window=5)
    state.votes.extend([
        MatchResult(cat_id="A", similarity=0.7),
        MatchResult(cat_id="B", similarity=0.7),
    ])

    assert state.fuse_votes().cat_id == "B"


def test_vote_fusion_empty_window_is_unknown():
    """창이 비어 있으면 Unknown 이다."""
    from lumipet.core.tracker import TrackState

    fused = TrackState(track_id=1).fuse_votes()
    assert fused.cat_id == "Unknown"
    assert fused.similarity == 0.0
    assert fused.is_known is False


def test_record_match_promotes_on_agreement():
    """같은 라벨이 반복되면 평소 경로로 상태가 올라간다."""
    import numpy as np
    from lumipet.core.tracker import TrackState
    from lumipet.core.types import MatchResult

    state = TrackState(track_id=1, vote_window=5)
    emb = np.ones(4, dtype=np.float32)
    for _ in range(3):
        state.record_match(emb, MatchResult(cat_id="Nabi", similarity=0.90), 0.70, 0.85, 0.55)

    assert state.committed.cat_id == "Nabi"
    assert state.state == "Locked"          # 0.90 >= th_lock
    assert state.frame_count == 3
    assert np.allclose(state.last_embedding, emb)


def test_identity_switch_clears_votes():
    """현재 프레임 라벨이 표시 라벨과 다르면 창을 비우고 Unknown 으로 강등한다."""
    import numpy as np
    from lumipet.core.tracker import TrackState
    from lumipet.core.types import MatchResult

    state = TrackState(track_id=1, vote_window=5)
    emb = np.ones(4, dtype=np.float32)
    for _ in range(3):
        state.record_match(emb, MatchResult(cat_id="Nabi", similarity=0.90), 0.70, 0.85, 0.55)

    state.record_match(emb, MatchResult(cat_id="Mimi", similarity=0.75), 0.70, 0.85, 0.55)

    assert len(state.votes) == 1            # 창이 비워지고 새 결과만 남는다
    assert state.committed.cat_id == "Mimi"
    assert state.state == "Unknown"


def test_identity_switch_survives_high_similarity():
    """전환 프레임에서는 update_state 를 건너뛴다.

    창을 비운 직후 committed 는 새 라벨 하나뿐이라 유사도가 th_lock 을 넘을 수 있다.
    그때 update_state 를 부르면 방금 내린 강등이 같은 프레임에서 되돌아가고,
    재매칭을 앞당기려던 목적이 무효가 된다.
    """
    import numpy as np
    from lumipet.core.tracker import TrackState
    from lumipet.core.types import MatchResult

    state = TrackState(track_id=1, vote_window=5)
    emb = np.ones(4, dtype=np.float32)
    for _ in range(3):
        state.record_match(emb, MatchResult(cat_id="Nabi", similarity=0.90), 0.70, 0.85, 0.55)
    assert state.state == "Locked"

    state.record_match(emb, MatchResult(cat_id="Mimi", similarity=0.95), 0.70, 0.85, 0.55)

    assert state.state == "Unknown"         # 0.95 >= th_lock 이어도 강등이 유지된다


def test_match_uses_current_frame_embedding():
    """매칭 입력은 누적 평균이 아니라 그 프레임의 임베딩이어야 한다."""
    from lumipet.models.reid.predict import ReIdPredictor
    from lumipet.core.types import Results, BBox, MatchResult
    from lumipet.core.config import Config
    from unittest.mock import MagicMock
    import numpy as np

    detector, extractor, matcher = MagicMock(), MagicMock(), MagicMock()
    extractor.store.get_all.return_value = (np.array([]), [])
    extractor.cfg.imgsz = 384
    extractor.predict.return_value = np.ones(512)

    cfg = Config()
    cfg.blur_threshold = 0.0        # 품질 필터 비활성
    cfg.candidate_interval = 1      # 매 프레임 재매칭
    cfg.lock_interval = 1
    cfg.unknown_interval = 1

    predictor = ReIdPredictor(detector, extractor, matcher, cfg)

    e1 = np.zeros(512); e1[0] = 1.0     # 프레임 1 임베딩
    e2 = np.zeros(512); e2[1] = 1.0     # 프레임 2 임베딩 — 직교
    extractor.predict_batch = MagicMock(side_effect=[np.array([e1]), np.array([e2])])
    matcher.match.return_value = MatchResult(cat_id="Nabi", similarity=0.90)

    img = np.zeros((200, 200, 3), dtype=np.uint8)
    box = BBox(x1=0, y1=0, x2=100, y2=100, track_id=5)
    detector.predict.return_value = Results(orig_img=img, path="", boxes=[box])

    predictor.inference(img)
    predictor.inference(img)

    # 누적 평균이었다면 두 번째 호출 인자는 (e1+e2)/sqrt(2) 였을 것이다
    second_arg = matcher.match.call_args_list[1][0][0]
    assert np.allclose(second_arg, e2)


def test_cache_hit_returns_committed():
    """매칭이 안 도는 프레임은 융합된 표시 라벨을 그대로 돌려준다."""
    from lumipet.models.reid.predict import ReIdPredictor
    from lumipet.core.types import Results, BBox, MatchResult
    from lumipet.core.config import Config
    from unittest.mock import MagicMock
    import numpy as np

    detector, extractor, matcher = MagicMock(), MagicMock(), MagicMock()
    extractor.store.get_all.return_value = (np.array([]), [])
    extractor.cfg.imgsz = 384
    extractor.predict.return_value = np.ones(512)
    extractor.predict_batch = MagicMock(side_effect=lambda crops: np.ones((len(crops), 512)))

    cfg = Config()
    cfg.blur_threshold = 0.0
    cfg.lock_interval = 60          # 한 번 Locked 되면 오래 캐시한다
    predictor = ReIdPredictor(detector, extractor, matcher, cfg)

    img = np.zeros((200, 200, 3), dtype=np.uint8)
    box = BBox(x1=0, y1=0, x2=100, y2=100, track_id=7)
    detector.predict.return_value = Results(orig_img=img, path="", boxes=[box])
    matcher.match.return_value = MatchResult(cat_id="Nabi", similarity=0.95)

    predictor.inference(img)                        # 1회차: 매칭 실행 -> Locked
    state = predictor.track_state_manager.tracks[7]
    assert state.state == "Locked"

    matcher.match.reset_mock()
    res = predictor.inference(img)                  # 2회차: 캐시 히트
    matcher.match.assert_not_called()
    assert res.match_results[0] is state.committed


def test_ensure_creates_with_manager_vote_window():
    """트랙 생성은 매니저의 책임이다. vote_window 도 매니저가 안다."""
    from lumipet.core.tracker import TrackStateManager

    manager = TrackStateManager(max_tracks=10, vote_window=3)
    state = manager.ensure(7)

    assert state.track_id == 7
    assert state.votes.maxlen == 3
    assert manager.ensure(7) is state          # 두 번째 호출은 같은 객체를 준다


def test_ensure_refreshes_lru_for_active_track():
    """매칭이 계속 도는 활성 트랙이 '가장 오래 안 쓴 트랙'으로 축출되면 안 된다.

    변경 전에는 ensure 경로가 LRU 순서를 갱신하지 않아, 캐시 히트가 아닌
    매칭 경로만 타는 트랙은 아무리 활성이어도 축출 후보로 남았다.
    """
    from lumipet.core.tracker import TrackStateManager

    manager = TrackStateManager(max_tracks=2, vote_window=5)
    manager.ensure(1)
    manager.ensure(2)
    manager.ensure(1)          # 트랙 1을 다시 만졌다 -> 최근 사용
    manager.ensure(3)          # 용량 초과 -> 가장 오래된 트랙 2가 축출되어야 한다

    assert set(manager.tracks) == {1, 3}


def test_update_track_delegates_to_ensure():
    """update_track 은 ensure + record_match 다. 생성·축출 로직을 따로 갖지 않는다."""
    from unittest.mock import patch
    from lumipet.core.tracker import TrackStateManager
    from lumipet.core.types import MatchResult
    import numpy as np

    manager = TrackStateManager(max_tracks=5, vote_window=5)
    with patch.object(TrackStateManager, "ensure", wraps=manager.ensure) as spy:
        manager.update_track(4, np.ones(8), MatchResult(cat_id="Nabi", similarity=0.9),
                             0.70, 0.85, 0.55)
        spy.assert_called_once_with(4)
    assert manager.tracks[4].committed.cat_id == "Nabi"


def test_identity_switch_is_logged():
    """개체 교체는 DEBUG 로그로 남는다. 진단 때 가장 필요한 사건이다."""
    from unittest.mock import patch
    from lumipet.core.tracker import TrackState
    from lumipet.core.types import MatchResult
    import numpy as np

    state = TrackState(track_id=9, vote_window=5)
    emb = np.ones(4, dtype=np.float32)
    for _ in range(3):
        state.record_match(emb, MatchResult(cat_id="Nabi", similarity=0.90), 0.70, 0.85, 0.55)

    with patch("lumipet.core.tracker.LOGGER") as mock_logger:
        state.record_match(emb, MatchResult(cat_id="Mimi", similarity=0.90), 0.70, 0.85, 0.55)

    logged = " ".join(str(c) for c in mock_logger.debug.call_args_list)
    assert "Nabi" in logged and "Mimi" in logged
    assert "switch" in logged.lower()


def test_track_lifecycle_is_logged():
    """트랙 생성과 축출도 DEBUG 로그로 남는다."""
    from unittest.mock import patch
    from lumipet.core.tracker import TrackStateManager

    manager = TrackStateManager(max_tracks=1, vote_window=5)
    with patch("lumipet.core.tracker.LOGGER") as mock_logger:
        manager.ensure(1)
        manager.ensure(2)      # 용량 1 -> 트랙 1 축출

    logged = " ".join(str(c) for c in mock_logger.debug.call_args_list)
    assert "creat" in logged.lower()
    assert "evict" in logged.lower()
