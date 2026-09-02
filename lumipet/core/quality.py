from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Any, Dict, Tuple
import cv2
import numpy as np

from lumipet.core import metrics
from lumipet.core.filters import laplacian_variance
from lumipet.utils.logger import LOGGER


class StatusLevel(str, Enum):
    EXCELLENT = "EXCELLENT"
    GOOD = "GOOD"
    WARN = "WARN"
    POOR = "POOR"
    UNCHECKED = "UNCHECKED"


@dataclass
class QualityMetrics:
    blur_score: float
    crop_w: int
    crop_h: int
    aspect_ratio: float
    det_conf: float
    is_valid: bool
    quality_score: float


@dataclass
class SuitabilityReport:
    label: str
    sample_count: int
    total_score: float
    quality_avg: float               # Raw average (0 ~ 100)
    quality_score_weighted: float    # Weighted score (0 ~ 30)
    detect_score: float              # Detection score (0 ~ 20)
    consistency_score: float         # Consistency score (0 ~ 25)
    diversity_score: float           # Diversity score (0 ~ 25)
    status_level: StatusLevel
    recommendations: List[str] = field(default_factory=list)
    front_anchor_idx: Optional[int] = None
    pruned_count: int = 0
    threshold: Optional[float] = None   # 이 개체 전용 매칭 임계값

    # TODO: 향후 FastAPI 백엔드 및 React 웹 대시보드 연동 시 JSON 직렬화(to_dict) 확장


class RegistrationQualityInspector:
    """
    등록 전용 엄격 품질 검증(Strict Gate) 및 BBox-Medoid 결합형 Re-ID 적합성 진단 엔진.
    """
    def __init__(
        self,
        min_blur: float = 30.0,
        min_size: int = 64,
        min_conf: float = 0.60,
        adaptive_blur_size: int = 512,
        adaptive_min_blur: float = 5.0,
        blur_imgsz: int = 384,
        identity_threshold_ratio: float = 0.8
    ) -> None:
        self.min_blur = min_blur
        self.min_size = min_size
        self.min_conf = min_conf
        self.adaptive_blur_size = adaptive_blur_size
        self.adaptive_min_blur = adaptive_min_blur
        self.blur_imgsz = blur_imgsz
        self.identity_threshold_ratio = identity_threshold_ratio

        LOGGER.debug(
            f"Initialized RegistrationQualityInspector: min_blur={self.min_blur}, "
            f"min_size={self.min_size}, min_conf={self.min_conf}, "
            f"adaptive_min_blur={self.adaptive_min_blur}"
        )

    def inspect_single_crop(self, crop: np.ndarray, det_conf: float, image_name: str = "") -> QualityMetrics:
        """
        단일 크롭 이미지의 블러, 해상도, 조도 및 유효성을 판별하고 품질 점수를 산출합니다.
        고해상도 및 고신뢰도 단색 고양이의 경우 적응형 블러 임계치를 적용합니다.
        """
        if crop is None or crop.size == 0:
            LOGGER.debug(f"Crop inspection [{image_name}]: Empty/None crop -> REJECTED")
            return QualityMetrics(0.0, 0, 0, 1.0, float(det_conf), False, 0.0)

        h, w = crop.shape[:2]
        aspect_ratio = float(w) / float(max(h, 1))

        # Size check
        if w < self.min_size or h < self.min_size:
            LOGGER.debug(
                f"Crop inspection [{image_name}]: Size too small ({w}x{h} < {self.min_size}) -> REJECTED"
            )
            return QualityMetrics(0.0, w, h, aspect_ratio, float(det_conf), False, 0.0)

        # Confidence check
        if det_conf < self.min_conf:
            LOGGER.debug(
                f"Crop inspection [{image_name}]: Low confidence ({det_conf:.2f} < {self.min_conf:.2f}) -> REJECTED"
            )
            return QualityMetrics(0.0, w, h, aspect_ratio, float(det_conf), False, 0.0)

        # Adaptive blur threshold for large crops with high confidence (e.g. solid white fur)
        effective_min_blur = self.min_blur
        if (w >= self.adaptive_blur_size or h >= self.adaptive_blur_size) and det_conf >= 0.85:
            effective_min_blur = self.adaptive_min_blur

        # Blur check. 추론 경로와 같은 함수를 써서 등록/추론 기준을 일치시킨다.
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur_var = laplacian_variance(crop, imgsz=self.blur_imgsz)
        if blur_var < effective_min_blur:
            LOGGER.debug(
                f"Crop inspection [{image_name}]: Motion blur detected "
                f"(Var={blur_var:.1f} < threshold={effective_min_blur:.1f}) -> REJECTED"
            )
            return QualityMetrics(blur_var, w, h, aspect_ratio, float(det_conf), False, 0.0)

        # Illumination check
        mean_brightness = float(np.mean(gray))
        if mean_brightness < 20.0 or mean_brightness > 240.0:
            LOGGER.debug(
                f"Crop inspection [{image_name}]: Poor illumination (Mean={mean_brightness:.1f}) -> REJECTED"
            )
            return QualityMetrics(blur_var, w, h, aspect_ratio, float(det_conf), False, 0.0)

        # Compute single-image quality score (0 ~ 100)
        s_blur = min(40.0, (blur_var / 50.0) * 40.0)
        s_res = min(30.0, (min(w, h) / 256.0) * 30.0)
        s_conf = min(30.0, (det_conf / 1.0) * 30.0)
        quality_score = float(np.clip(s_blur + s_res + s_conf, 0.0, 100.0))

        LOGGER.debug(
            f"Crop inspection [{image_name}]: Size={w}x{h}, Ratio={aspect_ratio:.2f}, "
            f"Blur={blur_var:.1f}, Conf={det_conf:.2f} -> PASS (Score: {quality_score:.1f})"
        )

        return QualityMetrics(
            blur_score=blur_var,
            crop_w=w,
            crop_h=h,
            aspect_ratio=aspect_ratio,
            det_conf=float(det_conf),
            is_valid=True,
            quality_score=quality_score
        )

    def evaluate_identity(
        self,
        embeddings: np.ndarray,
        aspect_ratios: List[float],
        qualities: List[QualityMetrics],
        label: str,
        other_embeddings: Optional[np.ndarray] = None
    ) -> SuitabilityReport:
        """
        BBox 종횡비 + Medoid 결합형 Front Anchor 선정 및 스마트 이상치 격리(Outlier Pruning)를
        통해 종합 적합도를 평가합니다.
        """
        n_samples = len(embeddings)
        recommendations = []

        if n_samples == 0:
            LOGGER.warning(f"'{label}': No valid images passed quality gate.")
            return SuitabilityReport(
                label=label,
                sample_count=0,
                total_score=0.0,
                quality_avg=0.0,
                quality_score_weighted=0.0,
                detect_score=0.0,
                consistency_score=0.0,
                diversity_score=0.0,
                status_level=StatusLevel.POOR,
                recommendations=["등록된 유효 사진이 없습니다. 재등록이 필요합니다."]
            )

        # 1. Quality Average Score (0 ~ 30 pts)
        raw_quality_avg = float(np.mean([q.quality_score for q in qualities])) if qualities else 0.0
        s_quality = round((raw_quality_avg / 100.0) * 30.0, 1)
        if raw_quality_avg < 40.0:
            LOGGER.warning(f"'{label}': Average image quality is low ({raw_quality_avg:.1f}/100).")
            recommendations.append("선명도 저조: 일부 사진의 해상도가 낮거나 흔들렸습니다. 선명한 고화질 사진을 권장합니다.")

        # 2. Detection Score (0 ~ 20 pts)
        raw_conf_avg = float(np.mean([q.det_conf for q in qualities])) if qualities else 0.0
        s_detect = round(min(20.0, raw_conf_avg * 20.0), 1)

        # 3. Consistency & Outlier Pruning (0 ~ 25 pts)
        pruned_count = 0
        # 1장뿐이면 intra 를 잴 수 없어 개체별 임계값을 추정하지 못한다. None 이면
        # 매처가 전역 임계값으로 되돌아간다.
        identity_threshold = None
        if n_samples == 1:
            s_consistency = 15.0
            s_diversity = 5.0
            front_anchor_idx = 0
            LOGGER.warning(f"'{label}': Only 1 valid image registered.")
            recommendations.append("등록 장수 부족: 현재 1장만 등록되어 있습니다. 최소 3~5장 이상 등록을 권장합니다.")
        else:
            # Check for outliers if n_samples >= 3
            active_indices = list(range(n_samples))
            if n_samples >= 3:
                active_indices, pruned_count = self._prune_outliers(embeddings, label)

            active_embeddings = embeddings[active_indices]
            active_aspect_ratios = [aspect_ratios[i] for i in active_indices]

            # 절대 유사도가 아니라 다른 개체 대비 분리도로 판정한다.
            # 임계값 0.05 / 0.25 는 두 모델 스냅샷과 5개체로 잡은 잠정치이며,
            # 등록 데이터가 쌓이면 재보정이 필요하다.
            sep_stats = metrics.identity_separation(active_embeddings, other_embeddings)
            mean_sim = sep_stats["intra_mean"]
            separation = sep_stats["separation"]

            # 개체별 매칭 임계값: impostor 평균과 genuine 평균 사이의 볼록 결합.
            # 전역 상수 하나로는 개체마다 다른 점수 스케일을 감당하지 못한다 —
            # 배포 영상에서 전역 0.433 은 lulu 를 전부 놓쳤고(TAR 0%),
            # 전역 0.20 은 white 에서 미등록 개체를 97% 수락했다.
            # ratio 0.8 은 개체 2마리로 잡은 잠정치이며 등록 개체가 늘면 재보정이 필요하다.
            # 근거: dev/notes/2026-08-22-similarity-diagnosis.md
            identity_threshold = float(
                sep_stats["inter_mean"] + self.identity_threshold_ratio * separation
            )

            LOGGER.debug(
                f"'{label}' Separation (Active set: {len(active_indices)}): "
                f"intra={mean_sim:.3f} inter={sep_stats['inter_mean']:.3f} sep={separation:.3f}"
            )
            if other_embeddings is None or len(other_embeddings) == 0:
                LOGGER.debug(f"'{label}': No other identities registered; separation is unanchored.")

            if separation < 0.05:
                s_consistency = 0.0
                LOGGER.warning(
                    f"'{label}': Separation from other identities is extremely low "
                    f"({separation:.2f} < 0.05). Possible wrong cat mixed in folder!"
                )
                recommendations.append("오라벨링 의심: 등록된 사진들이 다른 고양이와 잘 구분되지 않습니다. 다른 고양이 사진 혼입 여부를 확인해 주세요.")
            elif separation < 0.25:
                s_consistency = round(float((separation - 0.05) * 75.0 + 10.0), 1)
            else:
                s_consistency = 25.0

            # 4. Pose Diversity (BBox + Medoid Anchor, 0 ~ 25 pts)
            local_anchor_idx = self._select_front_anchor(active_aspect_ratios, active_embeddings, label=label)
            front_anchor_idx = active_indices[local_anchor_idx]
            anchor_emb = embeddings[front_anchor_idx]

            # Cosine distances from anchor (1 - cos_sim)
            dists = 1.0 - np.dot(active_embeddings, anchor_emb)
            dist_variance = float(np.var(dists))
            dist_range = float(np.ptp(dists))

            LOGGER.debug(
                f"'{label}' Anchor Distances: min={np.min(dists):.2f}, max={np.max(dists):.2f}, "
                f"var={dist_variance:.4f}, range={dist_range:.2f}"
            )

            # Sample count component (up to 15 pts)
            s_count = min(15.0, (len(active_indices) / 4.0) * 15.0)
            if len(active_indices) < 3:
                LOGGER.warning(f"'{label}': Only {len(active_indices)} images registered. Minimum 3~5 recommended.")
                recommendations.append(f"등록 장수 부족: 현재 {len(active_indices)}장 등록되어 있습니다. 최소 3~5장 이상 등록을 권장합니다.")

            # Spread variance component (up to 10 pts)
            if dist_range < 0.08:
                s_spread = 2.0
                LOGGER.warning(f"'{label}': Low pose distance spread ({dist_range:.2f}). Skewed to single viewpoint.")
                recommendations.append("시점 편향: 정면 등 특정 각도 위주로 등록되었습니다. 고양이의 '좌/우 측면 몸통' 사진을 추가해 주세요.")
            elif dist_range < 0.15:
                s_spread = 6.0
            else:
                s_spread = 10.0

            s_diversity = round(float(s_count + s_spread), 1)

        total_score = round(float(np.clip(s_quality + s_detect + s_consistency + s_diversity, 0.0, 100.0)), 1)

        # Status level
        if s_consistency == 0.0 or total_score < 50.0:
            status_level = StatusLevel.POOR
        elif total_score < 70.0:
            status_level = StatusLevel.WARN
        elif total_score < 85.0:
            status_level = StatusLevel.GOOD
        else:
            status_level = StatusLevel.EXCELLENT
            if not recommendations:
                recommendations.append("최적 등록 상태: 다각도 및 고화질 데이터가 고르게 확보되어 실시간 Re-ID에 최적화되었습니다.")

        LOGGER.debug(
            f"Suitability Evaluated ['{label}']: Total={total_score:.1f}, "
            f"Quality={s_quality:.1f}, Detect={s_detect:.1f}, Consistency={s_consistency:.1f}, "
            f"Diversity={s_diversity:.1f} -> [{status_level.value}]"
        )

        return SuitabilityReport(
            label=label,
            sample_count=n_samples,
            total_score=total_score,
            quality_avg=round(raw_quality_avg, 1),
            quality_score_weighted=s_quality,
            detect_score=s_detect,
            consistency_score=s_consistency,
            diversity_score=s_diversity,
            status_level=status_level,
            recommendations=recommendations,
            front_anchor_idx=front_anchor_idx,
            pruned_count=pruned_count,
            threshold=identity_threshold
        )

    def _prune_outliers(self, embeddings: np.ndarray, label: str) -> Tuple[List[int], int]:
        """
        개별 친화도(Affinity) 기반으로 이상치(Outlier) 1~2장을 탐지하여 격리합니다.
        """
        n = len(embeddings)
        sim_matrix = np.dot(embeddings, embeddings.T)
        
        # Calculate mean affinity to other images for each image
        affinities = []
        for i in range(n):
            other_sims = [sim_matrix[i, j] for j in range(n) if i != j]
            affinities.append(float(np.mean(other_sims)))

        median_aff = float(np.median(affinities))
        active_indices = []
        pruned_count = 0

        for i, aff in enumerate(affinities):
            # Outlier condition: affinity < 0.40 and noticeably below cluster median
            if aff < 0.40 and aff < (median_aff - 0.20) and pruned_count < max(1, int(n * 0.3)):
                LOGGER.warning(
                    f"'{label}': Image #{i} excluded as an outlier from consistency evaluation "
                    f"(Affinity={aff:.2f} vs Cluster Median={median_aff:.2f})."
                )
                pruned_count += 1
            else:
                active_indices.append(i)

        if not active_indices:
            active_indices = list(range(n))
            pruned_count = 0

        return active_indices, pruned_count

    def _select_front_anchor(self, aspect_ratios: List[float], embeddings: np.ndarray, label: str = "") -> int:
        """BBox 종횡비 분포로 정면 후보군을 좁히고, 후보군 내 Medoid를 선정합니다."""
        n = len(aspect_ratios)
        if n == 1:
            return 0

        sorted_indices = np.argsort(aspect_ratios)
        n_candidates = max(2, int(np.ceil(n * 0.4)))
        candidate_indices = sorted_indices[:n_candidates]

        LOGGER.debug(
            f"'{label}' Front Candidates selected by Aspect Ratio: indices={candidate_indices.tolist()}, "
            f"ratios={[round(aspect_ratios[i], 2) for i in candidate_indices]}"
        )

        if len(candidate_indices) == 1:
            return int(candidate_indices[0])

        candidate_embeddings = embeddings[candidate_indices]
        cand_sim = np.dot(candidate_embeddings, candidate_embeddings.T)
        cand_dist = 1.0 - cand_sim
        centralities = np.mean(cand_dist, axis=1)
        best_cand_idx = int(np.argmin(centralities))
        chosen_anchor = int(candidate_indices[best_cand_idx])

        LOGGER.debug(
            f"'{label}' Front Anchor (Medoid) chosen: Index={chosen_anchor} "
            f"(Centrality score: {centralities[best_cand_idx]:.4f})"
        )

        return chosen_anchor
