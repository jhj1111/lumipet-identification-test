from typing import Any, List, Optional, Tuple
import numpy as np
from lumipet.engine.predictor import BasePredictor
from lumipet.core.types import Results, MatchResult
from lumipet.core.tracker import TrackStateManager, TrackState
from lumipet.core.filters import ImageQualityFilter
from lumipet.core.preprocess import align_crop, get_multi_scale_crops


class ReIdPredictor(BasePredictor):
    """
    Predictor that combines Detection, Feature Extraction, and Matching.
    """
    def __init__(self, detector: Any, extractor: Any, matcher: Any, config: Optional[Any] = None) -> None:
        super().__init__(config)
        self.detector_predictor = detector.predict
        self.extractor = extractor
        self.extractor_predictor = extractor.predict
        self.matcher = matcher
        max_tracks = getattr(self.cfg, "max_tracks", 1000)
        self.vote_window = getattr(self.cfg, "vote_window", 5)
        self.track_state_manager = TrackStateManager(
            max_tracks=max_tracks, vote_window=self.vote_window
        )
        
        # Instantiate Quality Filter
        self.quality_filter = ImageQualityFilter(
            min_w=getattr(self.cfg, "min_bbox_width", 32),
            min_h=getattr(self.cfg, "min_bbox_height", 32),
            blur_th=getattr(self.cfg, "blur_threshold", 10.0),
            blur_imgsz=getattr(self.cfg, "imgsz", 384)
        )
        self.th_candidate = getattr(self.cfg, "threshold_candidate", 0.70)
        self.th_lock = getattr(self.cfg, "threshold_lock", 0.85)
        self.th_hysteresis = getattr(self.cfg, "threshold_hysteresis", 0.55)
        self.candidate_interval = getattr(self.cfg, "candidate_interval", 20)
        self.lock_interval = getattr(self.cfg, "lock_interval", 60)
        self.unknown_interval = getattr(self.cfg, "unknown_interval", 10)
        
        # Initialize extractor output dimension
        imgsz = extractor.cfg.imgsz
        dummy_emb = extractor.predict(np.zeros((imgsz, imgsz, 3), dtype=np.uint8))
        self.extractor_dim = dummy_emb.shape[0]
        
        # Load DB into matcher
        embeddings, labels = extractor.store.get_all(model_name=extractor.cfg.model_name)
        if len(labels) > 0:
            # Check for dimension mismatch
            db_dim = embeddings.shape[1]
            if self.extractor_dim != db_dim:
                raise ValueError(
                    f"Database embedding dimension ({db_dim}) does not match extractor output dimension ({self.extractor_dim}). "
                    f"Please delete your database file '{extractor.cfg.db_path}' and re-register the cats."
                )
            self.matcher.fit(embeddings, labels)
            # 개체별 임계값이 있으면 전역 threshold 대신 그것을 쓴다.
            self.matcher.set_identity_thresholds(extractor.store.get_identity_thresholds())
        else:
            from lumipet.utils.logger import LOGGER
            LOGGER.warning("Embedding database is empty.")


    def reset(self) -> None:
        """Reset the track state cache."""
        self.track_state_manager.tracks.clear()

    def _cached_result(self, track_id: Optional[int]) -> Tuple[MatchResult, np.ndarray]:
        """캐시된 표시 라벨과 마지막 프레임 임베딩. 없으면 Unknown 과 영벡터."""
        cached = self.track_state_manager.tracks.get(track_id) if track_id is not None else None
        if cached is not None and cached.committed is not None and cached.last_embedding is not None:
            return cached.committed, cached.last_embedding
        return (
            MatchResult(cat_id="Unknown", similarity=0.0, is_known=False),
            np.zeros(self.extractor_dim, dtype=np.float32),
        )

    def preprocess(self, im: Any) -> Any:
        return im

    def _plan_extraction(
        self,
        results: Results,
        img_pixels: Any,
        box_match_results: List[Optional[MatchResult]],
        box_embeddings: List[Optional[np.ndarray]],
    ) -> List[Tuple[int, List[np.ndarray], Optional[int], Optional[TrackState]]]:
        """품질과 재매칭 주기를 보고 추출이 필요한 박스만 골라낸다.

        추출이 불필요한 박스(품질 미달 · 캐시 히트)는 여기서 결과를 채우고 빠진다.
        """
        needs_extraction = []

        for idx, box in enumerate(results.boxes):
            track_id = box.track_id
            crop = box.crop(img_pixels)

            with self.profiler.profile("quality_filter"):
                is_valid = self.quality_filter.is_valid(crop)

            if not is_valid:
                box_match_results[idx], box_embeddings[idx] = self._cached_result(track_id)
                continue

            # Moments Alignment
            if getattr(self.cfg, "use_alignment", True):
                crop = align_crop(crop, method=getattr(self.cfg, "alignment_method", "moments"))

            # State Machine Scheduling Check
            run_matching = True
            state_obj = None
            if track_id is not None:
                state_obj = self.track_state_manager.ensure(track_id)
                run_matching = state_obj.should_match(self.candidate_interval, self.lock_interval, self.unknown_interval)

            if not run_matching and state_obj is not None and state_obj.committed is not None:
                self.track_state_manager.get_match(track_id)      # LRU 순서 갱신
                box_match_results[idx], box_embeddings[idx] = self._cached_result(track_id)
                state_obj.frame_count += 1                        # 캐시 프레임도 주기에 센다
                continue

            # Multi-scale crops generation
            if getattr(self.cfg, "use_multi_scale_crop", True):
                factors = getattr(self.cfg, "multi_scale_factors", [0.85, 1.0, 1.15])
                crops_to_extract = get_multi_scale_crops(img_pixels, box, factors)
                if getattr(self.cfg, "use_alignment", True):
                    crops_to_extract = [align_crop(c, method=getattr(self.cfg, "alignment_method", "moments")) for c in crops_to_extract]
            else:
                crops_to_extract = [crop]

            needs_extraction.append((idx, crops_to_extract, track_id, state_obj))

        return needs_extraction

    def _extract_batch(
        self,
        needs_extraction: List[Tuple[int, List[np.ndarray], Optional[int], Optional[TrackState]]],
    ) -> Tuple[np.ndarray, List[int]]:
        """박스마다 다른 개수의 크롭을 한 배치로 평탄화해 추출한다."""
        flat_crops = []
        crop_counts = []
        for _, crops_list, _, _ in needs_extraction:
            flat_crops.extend(crops_list)
            crop_counts.append(len(crops_list))

        with self.profiler.profile("extractor"):
            flat_embeddings = self.extractor.predict_batch(flat_crops)

        return flat_embeddings, crop_counts

    def _resolve_matches(
        self,
        needs_extraction: List[Tuple[int, List[np.ndarray], Optional[int], Optional[TrackState]]],
        flat_embeddings: np.ndarray,
        crop_counts: List[int],
        box_match_results: List[Optional[MatchResult]],
        box_embeddings: List[Optional[np.ndarray]],
    ) -> None:
        """배치 결과를 박스별로 되돌리고, 그 프레임 임베딩으로 매칭한다."""
        curr_offset = 0
        for i, (idx, _crops_list, _track_id, state_obj) in enumerate(needs_extraction):
            count = crop_counts[i]
            box_embs = flat_embeddings[curr_offset : curr_offset + count]
            curr_offset += count

            # Mean pooling over multiple scales
            embedding = np.mean(box_embs, axis=0)
            norm = np.linalg.norm(embedding)
            if norm > 1e-6:
                embedding = embedding / norm

            # 매칭 입력은 그 프레임의 임베딩이다. 트랙 이력은 임베딩이 아니라
            # 매칭 결과로 누적되므로 개체가 바뀌어도 입력이 오염되지 않는다.
            with self.profiler.profile("matcher"):
                match_res = self.matcher.match(embedding)

            if state_obj is not None:
                state_obj.record_match(
                    embedding,
                    match_res,
                    self.th_candidate,
                    self.th_lock,
                    self.th_hysteresis,
                )
                match_res = state_obj.committed

            box_match_results[idx] = match_res
            box_embeddings[idx] = embedding

    def inference(self, im: Any) -> Results:
        """검출 → 품질·스케줄 판정 → 배치 추출 → 매칭."""
        with self.profiler.profile("detection"):
            # 검출기에는 프레임(ndarray)만 넘어가므로 영상인지 알 수 없다. 직접 알려준다.
            results = self.detector_predictor(im, streaming=self.streaming)
        img_pixels = results.orig_img

        n_boxes = len(results.boxes)
        box_match_results: List[Optional[MatchResult]] = [None] * n_boxes
        box_embeddings: List[Optional[np.ndarray]] = [None] * n_boxes

        needs_extraction = self._plan_extraction(
            results, img_pixels, box_match_results, box_embeddings
        )
        if needs_extraction:
            flat_embeddings, crop_counts = self._extract_batch(needs_extraction)
            self._resolve_matches(
                needs_extraction, flat_embeddings, crop_counts,
                box_match_results, box_embeddings,
            )

        results.match_results = box_match_results
        matched = {idx for idx, *_ in needs_extraction}
        results.matched_now = [idx in matched for idx in range(n_boxes)]
        results.track_states = [
            self.track_state_manager.tracks[b.track_id].state
            if b.track_id is not None and b.track_id in self.track_state_manager.tracks else None
            for b in results.boxes
        ]
        if any(emb is not None for emb in box_embeddings):
            results.embeddings = np.vstack(box_embeddings)

        return results

    def postprocess(self, preds: Any, img: Any, orig_img: Any) -> Results:
        return preds


