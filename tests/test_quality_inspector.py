import cv2
import numpy as np
import pytest
from lumipet.core.filters import laplacian_variance
from lumipet.core.quality import (
    QualityMetrics,
    SuitabilityReport,
    RegistrationQualityInspector,
    StatusLevel
)

def test_quality_metrics_dto():
    qm = QualityMetrics(
        blur_score=45.2,
        crop_w=200,
        crop_h=250,
        aspect_ratio=0.8,
        det_conf=0.92,
        is_valid=True,
        quality_score=85.0
    )
    assert qm.is_valid is True
    assert qm.quality_score == 85.0

def test_inspect_single_crop_blur_and_size():
    inspector = RegistrationQualityInspector(min_blur=30.0, min_size=64, min_conf=0.60)
    
    # 1. Very small crop (invalid)
    tiny_crop = np.zeros((32, 32, 3), dtype=np.uint8)
    res_tiny = inspector.inspect_single_crop(tiny_crop, det_conf=0.9)
    assert res_tiny.is_valid is False
    assert res_tiny.crop_w == 32
    
    # 2. Solid color crop (low blur variance -> invalid)
    solid_crop = np.full((128, 128, 3), 128, dtype=np.uint8)
    res_solid = inspector.inspect_single_crop(solid_crop, det_conf=0.9)
    assert res_solid.is_valid is False
    assert res_solid.blur_score < 5.0
    
    # 3. High texture / sharp crop (valid)
    np.random.seed(42)
    sharp_crop = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    res_sharp = inspector.inspect_single_crop(sharp_crop, det_conf=0.85)
    assert res_sharp.is_valid is True
    assert res_sharp.blur_score >= 30.0

def test_inspect_single_crop_adaptive_blur():
    # Large solid image (550x550) with high confidence should pass adaptive blur threshold (5.0)
    inspector = RegistrationQualityInspector(min_blur=30.0, min_size=64, min_conf=0.60, adaptive_blur_size=512, adaptive_min_blur=5.0)
    
    np.random.seed(42)
    # Generate low-resolution noise then upscale with interpolation to get controlled blur
    small = np.random.randint(70, 190, (40, 40, 3), dtype=np.uint8)
    large_crop = cv2.resize(small, (550, 550), interpolation=cv2.INTER_CUBIC)

    # 선명도는 추출기 입력 크기(384)로 정규화해 측정한다. 원본 해상도로 재면
    # 큰 크롭일수록 값이 낮게 나와 임계값이 의미를 잃는다.
    blur_var = laplacian_variance(large_crop, imgsz=384)
    assert 5.0 <= blur_var < 30.0

    res = inspector.inspect_single_crop(large_crop, det_conf=0.92)
    assert res.is_valid is True
    assert res.blur_score == blur_var

def test_evaluate_identity_bbox_medoid():
    inspector = RegistrationQualityInspector()
    
    np.random.seed(42)
    base_vec = np.random.randn(128)
    base_vec /= np.linalg.norm(base_vec)
    
    def make_vector_with_sim(sim: float):
        noise = np.random.randn(128)
        noise -= noise.dot(base_vec) * base_vec
        noise /= np.linalg.norm(noise)
        v = sim * base_vec + np.sqrt(max(0.0, 1.0 - sim**2)) * noise
        return v / np.linalg.norm(v)

    # 3 Front candidates (sim 0.95, 0.94, 0.93), 2 Side candidates (sim 0.78, 0.75)
    e1 = make_vector_with_sim(0.95)
    e2 = make_vector_with_sim(0.94)
    e3 = make_vector_with_sim(0.93)
    e4 = make_vector_with_sim(0.78)
    e5 = make_vector_with_sim(0.75)
    
    embeddings = np.array([e1, e2, e3, e4, e5], dtype=np.float32)
    aspect_ratios = [0.65, 0.68, 0.72, 1.30, 1.45]
    qualities = [
        QualityMetrics(50.0, 200, 300, 0.65, 0.95, True, 90.0),
        QualityMetrics(60.0, 200, 300, 0.68, 0.95, True, 95.0),
        QualityMetrics(45.0, 200, 300, 0.72, 0.90, True, 88.0),
        QualityMetrics(40.0, 300, 200, 1.30, 0.88, True, 80.0),
        QualityMetrics(42.0, 320, 220, 1.45, 0.85, True, 82.0),
    ]
    
    report = inspector.evaluate_identity(embeddings, aspect_ratios, qualities, label="Nabi")
    
    assert report.label == "Nabi"
    assert report.sample_count == 5
    assert report.front_anchor_idx in [0, 1, 2]
    assert report.total_score >= 80.0
    assert report.quality_score_weighted > 0.0
    assert report.detect_score > 0.0
    assert report.status_level in [StatusLevel.EXCELLENT, StatusLevel.GOOD]

def test_evaluate_identity_outlier_pruning():
    inspector = RegistrationQualityInspector()
    
    np.random.seed(42)
    base_vec = np.random.randn(128)
    base_vec /= np.linalg.norm(base_vec)
    
    def make_vector_with_sim(sim: float):
        noise = np.random.randn(128)
        noise -= noise.dot(base_vec) * base_vec
        noise /= np.linalg.norm(noise)
        v = sim * base_vec + np.sqrt(max(0.0, 1.0 - sim**2)) * noise
        return v / np.linalg.norm(v)

    # 3 identical cats (~0.85 sim), 1 wrong cat (sim 0.15)
    e1 = make_vector_with_sim(0.88)
    e2 = make_vector_with_sim(0.85)
    e3 = make_vector_with_sim(0.82)
    e4 = make_vector_with_sim(0.15)
    
    embeddings = np.array([e1, e2, e3, e4], dtype=np.float32)
    aspect_ratios = [0.8, 0.85, 0.9, 1.2]
    qualities = [
        QualityMetrics(50.0, 200, 200, 0.8, 0.9, True, 90.0),
        QualityMetrics(50.0, 200, 200, 0.85, 0.9, True, 90.0),
        QualityMetrics(50.0, 200, 200, 0.9, 0.9, True, 90.0),
        QualityMetrics(50.0, 200, 200, 1.2, 0.9, True, 90.0)
    ]
    
    report = inspector.evaluate_identity(embeddings, aspect_ratios, qualities, label="Titi")
    assert report.pruned_count == 1
    # Consistency should be recovered to 25.0 after pruning e4
    assert report.consistency_score == 25.0
    assert report.status_level in [StatusLevel.EXCELLENT, StatusLevel.GOOD]
