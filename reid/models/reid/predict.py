import time
from typing import Any, Optional
import numpy as np
import cv2
from reid.engine.predictor import BasePredictor
from reid.core.types import Results, MatchResult
from reid.core.tracker import TrackStateManager, TrackState
from reid.core.filters import ImageQualityFilter
from reid.core.preprocess import align_crop, get_multi_scale_crops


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
        self.track_state_manager = TrackStateManager(max_tracks=max_tracks)
        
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
            from reid.utils.logger import LOGGER
            LOGGER.warning("Embedding database is empty.")


    def reset(self) -> None:
        """Reset the track state cache."""
        self.track_state_manager.tracks.clear()

    def preprocess(self, im: Any) -> Any:
        return im

    def inference(self, im: Any) -> Results:
        """Detect bounding boxes, crop and filter by quality, then apply state-machine Re-ID in batch."""
        with self.profiler.profile("detection"):
            # 검출기에는 프레임(ndarray)만 넘어가므로 영상인지 알 수 없다. 직접 알려준다.
            results = self.detector_predictor(im, streaming=self.streaming)
        img_pixels = results.orig_img
        
        n_boxes = len(results.boxes)
        box_match_results = [None] * n_boxes
        box_embeddings = [None] * n_boxes
        
        # Pass 1: Collect crops needing extraction
        needs_extraction = []  # List of: (idx, crops_list, track_id, state_obj)
        
        for idx, box in enumerate(results.boxes):
            track_id = box.track_id
            crop = box.crop(img_pixels)
            
            with self.profiler.profile("quality_filter"):
                is_valid = self.quality_filter.is_valid(crop)
                
            if not is_valid:
                cached = self.track_state_manager.tracks.get(track_id) if track_id is not None else None
                if cached is not None and cached.match_result is not None:
                    box_match_results[idx] = cached.match_result
                    box_embeddings[idx] = cached.get_mean_embedding(use_weighted=getattr(self.cfg, "use_weighted_mean", True))
                else:
                    box_match_results[idx] = MatchResult(cat_id="Unknown", similarity=0.0, is_known=False)
                    box_embeddings[idx] = np.zeros(self.extractor_dim, dtype=np.float32)
                continue
            
            # Moments Alignment
            if getattr(self.cfg, "use_alignment", True):
                crop = align_crop(crop, method=getattr(self.cfg, "alignment_method", "moments"))
                
            # State Machine Scheduling Check
            run_matching = True
            state_obj = None
            if track_id is not None:
                if track_id not in self.track_state_manager.tracks:
                    if len(self.track_state_manager.tracks) >= self.track_state_manager.max_tracks:
                        first_key = next(iter(self.track_state_manager.tracks))
                        self.track_state_manager.tracks.pop(first_key)
                    self.track_state_manager.tracks[track_id] = TrackState(track_id)
                state_obj = self.track_state_manager.tracks[track_id]
                run_matching = state_obj.should_match(self.candidate_interval, self.lock_interval, self.unknown_interval)
            
            if not run_matching and state_obj is not None and state_obj.match_result is not None:
                self.track_state_manager.get_match(track_id, use_weighted=getattr(self.cfg, "use_weighted_mean", True))
                box_match_results[idx] = state_obj.match_result
                box_embeddings[idx] = state_obj.get_mean_embedding(use_weighted=getattr(self.cfg, "use_weighted_mean", True))
                state_obj.frame_count += 1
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
            
        # Pass 2: Execute batch extraction and matching
        if needs_extraction:
            # Flatten list of crops for batch prediction
            flat_crops = []
            crop_counts = []
            for item in needs_extraction:
                flat_crops.extend(item[1])
                crop_counts.append(len(item[1]))
                
            with self.profiler.profile("extractor"):
                flat_embeddings = self.extractor.predict_batch(flat_crops)
                
            # Unflatten and average embeddings per box
            curr_offset = 0
            for i, (idx, crops_list, track_id, state_obj) in enumerate(needs_extraction):
                count = crop_counts[i]
                box_embs = flat_embeddings[curr_offset : curr_offset + count]
                curr_offset += count
                
                # Mean pooling over multiple scales
                embedding = np.mean(box_embs, axis=0)
                norm = np.linalg.norm(embedding)
                if norm > 1e-6:
                    embedding = embedding / norm
                    
                # Aggregate mean embedding (with history)
                historical_embs = [obs["embedding"] for obs in state_obj.observations] if state_obj is not None else []
                
                # Check if weighted mean embedding is enabled
                use_weighted = getattr(self.cfg, "use_weighted_mean", True)
                if use_weighted and state_obj is not None and len(state_obj.observations) > 0:
                    historical_weights = [obs.get("weight", 1.0) for obs in state_obj.observations]
                    
                    # Calculate current frame quality score as weight (blur_score * area)
                    h_b, w_b = crops_list[0].shape[:2]
                    gray = cv2.cvtColor(crops_list[0], cv2.COLOR_BGR2GRAY)
                    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    curr_weight = max(1e-3, blur_score * (w_b * h_b))
                    
                    all_embs = historical_embs + [embedding]
                    all_weights = historical_weights + [curr_weight]
                    
                    weighted_sum = sum(e * w for e, w in zip(all_embs, all_weights))
                    mean_emb = weighted_sum / sum(all_weights)
                    norm_w = np.linalg.norm(mean_emb)
                    if norm_w > 1e-6:
                        mean_emb = mean_emb / norm_w
                else:
                    # Unweighted fallback
                    all_embs = historical_embs + [embedding]
                    mean_emb = np.mean(all_embs, axis=0)
                    norm_u = np.linalg.norm(mean_emb)
                    if norm_u > 1e-6:
                        mean_emb = mean_emb / norm_u
                        
                # Match
                with self.profiler.profile("matcher"):
                    match_res = self.matcher.match(mean_emb)
                    
                # State transition
                if state_obj is not None:
                    state_obj.update_state(match_res.similarity, self.th_candidate, self.th_lock, self.th_hysteresis)
                    
                    # Save current observation with weight info
                    obs_weight = 1.0
                    if use_weighted:
                        h_b, w_b = crops_list[0].shape[:2]
                        gray = cv2.cvtColor(crops_list[0], cv2.COLOR_BGR2GRAY)
                        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                        obs_weight = max(1e-3, blur_score * (w_b * h_b))
                        
                    state_obj.add_observation(embedding, match_res, is_match_run=True, weight=obs_weight)
                    
                box_match_results[idx] = match_res
                box_embeddings[idx] = mean_emb
            
        results.match_results = box_match_results
        if any(emb is not None for emb in box_embeddings):
            results.embeddings = np.vstack(box_embeddings)
            
        return results

    def postprocess(self, preds: Any, img: Any, orig_img: Any) -> Results:
        return preds


