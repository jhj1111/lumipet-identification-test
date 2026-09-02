from abc import abstractmethod
from typing import Any, Optional, List, Tuple, Dict
import os
import cv2
import numpy as np

from lumipet.engine.model import BaseModel
from lumipet.engine.trainer import BaseTrainer
from lumipet.models.extractor.embedding import EmbeddingStore
from lumipet.models.extractor.predict import ExtractorPredictor
from lumipet.core.quality import RegistrationQualityInspector, SuitabilityReport, StatusLevel, QualityMetrics
from lumipet.utils.logger import LOGGER


class ExtractorModel(BaseModel):
    """
    Feature Extractor Model wrapper with Strict Registration Quality Control,
    Adaptive Fallback, and Suitability Scoring.
    """
    def __init__(
            self,
            model_path: Optional[str] = None,
            model_name: Optional[str] = None,
            db_path: Optional[str] = None,
            cfg=None
        ) -> None:
        from lumipet.core.config import get_config
        cfg_inst = cfg or get_config()
        db_path = db_path or cfg_inst.db_path
        m_path = model_path or cfg_inst.extractor_weights
        m_name = model_name or cfg_inst.model_name

        super().__init__(m_path, task="reid", cfg=cfg_inst)
        self.model_name = m_name
        self._load_model(self.model_path)
        self.store = EmbeddingStore(db_path)
        self.detector = None
        self.quality_inspector = RegistrationQualityInspector(
            min_blur=getattr(self.cfg, "reg_blur_threshold", 30.0),
            min_size=getattr(self.cfg, "reg_min_crop_size", 64),
            min_conf=getattr(self.cfg, "reg_min_det_conf", 0.60),
            adaptive_blur_size=getattr(self.cfg, "reg_adaptive_blur_size", 512),
            adaptive_min_blur=getattr(self.cfg, "reg_adaptive_min_blur", 5.0),
            blur_imgsz=getattr(self.cfg, "imgsz", 384),
            identity_threshold_ratio=getattr(self.cfg, "identity_threshold_ratio", 0.8)
        )

    @abstractmethod
    def _load_model(self, model_path: str) -> None:
        pass

    def _get_predictor(self) -> ExtractorPredictor:
        """Return the shared predictor class."""
        # ONNX 백엔드에서는 self.model 이 None 이다. backend 로 감싸지 않으면 None.half() 로 터진다.
        if (getattr(self, "backend", "torch") == "torch"
                and getattr(self.cfg, "fp16", False) and "cuda" in str(self.cfg.device)):
            if hasattr(self.model, "half"):
                self.model.half()
        predictor = ExtractorPredictor(
            self.cfg,
            backend=getattr(self, "backend", "torch"),
            session=getattr(self, "session", None),
            embedding_size=getattr(self, "embedding_size", None) or None,
        )
        predictor.setup_model(self.model)   # onnx 백엔드에서는 None
        return predictor

    def _ensure_detector(self):
        """Lazy load YOLO detector if not provided."""
        if self.detector is None:
            from lumipet.container import build_detector
            self.detector = build_detector(self.cfg)

    def _require_torch(self, op: str) -> None:
        """ONNX 백엔드는 추론 전용이다."""
        if getattr(self, "backend", "torch") != "torch":
            raise RuntimeError(
                f"'{op}' requires a PyTorch checkpoint, but extractor_weights is "
                f"'{self.model_path}' (ONNX backend, inference only). "
                f"Set extractor_weights to a .pth file."
            )

    def train(self):
        self._require_torch("train")
        return super().train()

    def export(self, output_path: Optional[str] = None) -> str:
        """Export the extractor model to ONNX format."""
        self._require_torch("export")
        if self.predictor is None:
            self.predictor = self._get_predictor()
        return self.predictor.export(output_path)

    @abstractmethod
    def _get_trainer(self) -> BaseTrainer:
        """Return the training wrapper."""
        pass

    @abstractmethod
    def _get_validator(self) -> BaseTrainer:
        """Return the validation wrapper."""
        pass

    # -------------------------------------------------------------------------
    # Public Registration APIs
    # -------------------------------------------------------------------------

    def register(self, source: str, label: str = "", verbose: Optional[bool] = None) -> None:
        """
        Extract features and save to embedding store with Strict Quality Filtering,
        Tier-2 Fallback for solid coats, and automatic suitability profile generation.
        """
        if not os.path.exists(source):
            LOGGER.error(f"Register source '{source}' does not exist.")
            return

        image_files = self._collect_image_files(source, label)
        if not image_files:
            LOGGER.warning(f"No image files found in '{source}'.")
            return

        valid_registrations, dup_count = self._filter_duplicate_hashes(image_files)
        if dup_count > 0:
            LOGGER.info(f"Skipped {dup_count} duplicate image(s) via MD5 hash.")

        if not valid_registrations:
            LOGGER.info("No new unique images to register.")
            return

        LOGGER.info(f"Registering {len(valid_registrations)} new unique image(s) with Strict Quality Gate...")
        self.register_batch_images(valid_registrations)

    def register_batch_images(self, image_data: List[Tuple[str, str, str]]) -> None:
        """
        Crop via YOLO detector, filter with Strict & Adaptive Gate (with Top-K fallback),
        extract embeddings, save to SQLite, and evaluate suitability profiles.
        """
        from tqdm import tqdm

        self._ensure_detector()
        predictor = self._get_predictor()
        batch_size = getattr(self.cfg, "batch_size", 16)

        # Group images by label
        by_label: Dict[str, List[Tuple[str, str]]] = {}
        for img_path, img_label, img_hash in image_data:
            by_label.setdefault(img_label, []).append((img_path, img_hash))

        total_passed = 0
        total_rejected = 0
        total_fallback = 0
        label_reports: Dict[str, SuitabilityReport] = {}

        for label, items in tqdm(by_label.items()):
            valid_items, rejected_count, fallback_count = self._detect_and_filter_crops(items, label)
            total_passed += len(valid_items)
            total_rejected += rejected_count
            total_fallback += fallback_count

            if not valid_items:
                LOGGER.error(f"All images for label '{label}' were rejected by Strict Quality Gate. Nothing registered.")
                continue

            self._extract_and_store_embeddings(valid_items, label, predictor, batch_size)
            report = self._evaluate_and_save_profile(label)
            if report:
                label_reports[label] = report

        self._print_registration_summary(label_reports, total_passed, total_rejected, total_fallback)

    # -------------------------------------------------------------------------
    # Modular Internal Helpers for Clean Architecture & Readability
    # -------------------------------------------------------------------------

    def _collect_image_files(self, source: str, label: str) -> List[Tuple[str, str]]:
        """Collect all image paths and associated labels from directory or file."""
        image_files = []
        if os.path.isdir(source):
            labels = [d for d in os.listdir(source) if os.path.isdir(os.path.join(source, d))]
            LOGGER.info(f"Scanning directory for registration: '{source}' (Found {len(labels)} label(s))")
            for s_label in labels:
                label_dir = os.path.join(source, s_label)
                for root, _, files in os.walk(label_dir):
                    for f in files:
                        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                            image_files.append((os.path.join(root, f), s_label))
        else:
            image_files.append((source, label))
        return image_files

    def _filter_duplicate_hashes(self, image_files: List[Tuple[str, str]]) -> Tuple[List[Tuple[str, str, str]], int]:
        """Filter out images whose MD5 hash already exists in DB."""
        from lumipet.utils import calculate_md5
        cursor = self.store.conn.cursor()
        cursor.execute("SELECT image_hash FROM embeddings")
        existing_hashes = {row[0] for row in cursor.fetchall() if row[0] is not None}

        valid_registrations = []
        dup_count = 0
        for img_path, img_label in image_files:
            try:
                img_hash = calculate_md5(img_path)
                if img_hash not in existing_hashes:
                    valid_registrations.append((img_path, img_label, img_hash))
                else:
                    dup_count += 1
            except Exception as e:
                LOGGER.error(f"Error reading {img_path}: {e}")
        return valid_registrations, dup_count

    def _detect_and_filter_crops(
        self, items: List[Tuple[str, str]], label: str
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        """
        Detect cats with YOLO, filter with Strict & Adaptive Gate, and apply Tier-2 Fallback
        if fewer than 3 images pass.
        Returns: (valid_items, rejected_count, fallback_count)
        """
        tier1_passed: List[Dict[str, Any]] = []
        rejected_candidates: List[Dict[str, Any]] = []

        for img_path, img_hash in items:
            img_name = os.path.basename(img_path)
            im = cv2.imread(img_path)
            if im is None or im.size == 0:
                LOGGER.warning(f"Failed to read image '{img_path}'. Skipping.")
                continue

            try:
                det_res = self.detector.predict(im)
                boxes = det_res.boxes if hasattr(det_res, "boxes") else []
            except Exception as e:
                LOGGER.error(f"Detection failed for '{img_path}': {e}")
                boxes = []

            if len(boxes) == 0:
                LOGGER.warning(f"Strict Gate [{img_name}]: No cat detected. REJECTED.")
                continue
            elif len(boxes) > 1:
                LOGGER.warning(f"Strict Gate [{img_name}]: Multiple cats detected ({len(boxes)}). REJECTED.")
                continue

            box = boxes[0]
            crop = box.crop(det_res.orig_img)
            conf = float(getattr(box, "conf", 1.0))

            qm = self.quality_inspector.inspect_single_crop(crop, det_conf=conf, image_name=img_name)
            item_record = {
                "crop": crop,
                "path": img_path,
                "hash": img_hash,
                "qm": qm,
                "aspect_ratio": qm.aspect_ratio
            }

            if qm.is_valid:
                tier1_passed.append(item_record)
            else:
                rejected_candidates.append(item_record)

        # Tier 2 Fallback: If ALL images failed Tier 1 (0 passed), rescue best candidates up to 3
        fallback_count = 0
        if len(tier1_passed) == 0 and rejected_candidates:
            # Sort rejected candidates by confidence * resolution
            rejected_candidates.sort(
                key=lambda x: (x["qm"].det_conf, min(x["qm"].crop_w, x["qm"].crop_h)),
                reverse=True
            )
            min_target_samples = min(3, len(rejected_candidates))
            rescued = rejected_candidates[:min_target_samples]
            for r in rescued:
                r["qm"].is_valid = True
                tier1_passed.append(r)
                fallback_count += 1
                LOGGER.warning(
                    f"Tier-2 Fallback [{os.path.basename(r['path'])}]: Rescued candidate for '{label}' "
                    f"(Conf={r['qm'].det_conf:.2f}, Size={r['qm'].crop_w}x{r['qm'].crop_h})."
                )

        rejected_count = len(items) - len(tier1_passed)
        return tier1_passed, rejected_count, fallback_count

    def _extract_and_store_embeddings(
        self, valid_items: List[Dict[str, Any]], label: str, predictor: ExtractorPredictor, batch_size: int
    ) -> None:
        """Run batch inference on crops and insert embeddings with quality metadata into SQLite."""
        valid_crops = [it["crop"] for it in valid_items]
        valid_paths = [it["path"] for it in valid_items]
        valid_hashes = [it["hash"] for it in valid_items]
        valid_metas = [{
            "blur_score": it["qm"].blur_score,
            "crop_w": it["qm"].crop_w,
            "crop_h": it["qm"].crop_h,
            "aspect_ratio": it["qm"].aspect_ratio,
            "det_conf": it["qm"].det_conf,
            "quality_score": it["qm"].quality_score
        } for it in valid_items]

        extracted_embeddings = []
        for idx in range(0, len(valid_crops), batch_size):
            chunk_crops = valid_crops[idx:idx + batch_size]
            chunk_embs = predictor.predict_batch(chunk_crops)
            extracted_embeddings.append(chunk_embs)

        all_embeddings = np.vstack(extracted_embeddings) if extracted_embeddings else np.empty((0, 0))

        self.store.add_batch(
            embeddings=all_embeddings,
            labels=[label] * len(valid_paths),
            image_paths=valid_paths,
            image_hashes=valid_hashes,
            model_name=self.cfg.model_name,
            quality_metas=valid_metas
        )

    def _evaluate_and_save_profile(self, label: str) -> Optional[SuitabilityReport]:
        """Query all stored embeddings for label and evaluate/save identity profile."""
        cursor = self.store.conn.cursor()
        cursor.execute(
            "SELECT embedding, aspect_ratio, blur_score, crop_w, crop_h, det_conf, quality_score "
            "FROM embeddings WHERE label = ? AND model_name = ?",
            (label, self.cfg.model_name)
        )
        rows = cursor.fetchall()
        if not rows:
            return None

        lbl_embs = np.vstack([np.frombuffer(r[0], dtype=np.float32) for r in rows])
        lbl_ratios = [r[1] if r[1] is not None else 1.0 for r in rows]
        lbl_qualities = [
            QualityMetrics(
                blur_score=r[2] or 0.0,
                crop_w=r[3] or 0,
                crop_h=r[4] or 0,
                aspect_ratio=r[1] or 1.0,
                det_conf=r[5] or 1.0,
                is_valid=True,
                quality_score=r[6] or 0.0
            ) for r in rows
        ]

        # 다른 개체의 임베딩을 함께 넘겨 "이 고양이가 나머지와 구분되는가"를 재게 한다.
        cursor.execute(
            "SELECT embedding FROM embeddings WHERE label != ? AND model_name = ?",
            (label, self.cfg.model_name)
        )
        other_rows = cursor.fetchall()
        other_embs = (np.vstack([np.frombuffer(r[0], dtype=np.float32) for r in other_rows])
                      if other_rows else None)

        report = self.quality_inspector.evaluate_identity(
            embeddings=lbl_embs,
            aspect_ratios=lbl_ratios,
            qualities=lbl_qualities,
            label=label,
            other_embeddings=other_embs
        )
        self.store.save_identity_profile(report)
        return report

    def _print_registration_summary(
        self, label_reports: Dict[str, SuitabilityReport], total_passed: int, total_rejected: int, total_fallback: int
    ) -> None:
        """Print structured registration summary table to console."""
        summary_log = f"""\
            \n========================================================================================================================\
            \n[Lumipet Re-ID Registration Summary] Total Passed: {total_passed}, Rejected: {total_rejected} (Fallback Rescued: {total_fallback})\
            \n------------------------------------------------------------------------------------------------------------------------\
            \n{'Label':<12} {'Count':<8} {'Quality(0-30)':<15} {'Detect(0-20)':<14} {'Consistency(0-25)':<19} {'Diversity(0-25)':<17} {'Total Score':<13} {'Status'}\
            \n------------------------------------------------------------------------------------------------------------------------\n"""

        for lbl, rep in label_reports.items():
            status_str = f"[{rep.status_level.value}]"
            pruned_info = f" ({rep.pruned_count} Pruned)" if rep.pruned_count > 0 else ""
            c_str = f"{rep.consistency_score:.1f}{pruned_info}"
            summary_log += f"{lbl:<12} {rep.sample_count:<8} {rep.quality_score_weighted:<15.1f} {rep.detect_score:<14.1f} "
            summary_log += f"{c_str:<19} {rep.diversity_score:<17.1f} {rep.total_score:<13.1f} {status_str}\n"
        summary_log += "========================================================================================================================"
        LOGGER.info(summary_log)

    def save_db(self) -> None:
        """Deprecated: SQLite auto-saves."""
        pass