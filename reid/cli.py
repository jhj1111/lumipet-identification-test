import os
import sys
from pathlib import Path

from reid.container import build_detector, build_extractor, build_matcher
from reid.core.config import get_config
from reid.models import ReIdModel


def main() -> None:
    from reid.utils import setup_cuda_libs, set_logging, LOGGER
    setup_cuda_libs()


    # 1. Load config and handle CLI overrides (key=value)
    cfg = get_config()
    set_logging(verbose=getattr(cfg, "verbose", "INFO"), log_file=getattr(cfg, "log_file", None))


    
    # 2. Set positional mode if provided
    if len(sys.argv) > 1 and "=" not in sys.argv[1]:
        cfg.mode = sys.argv[1]
    
    # 3. Convert digit source to int
    if isinstance(cfg.source, str) and cfg.source.isdigit():
        cfg.source = int(cfg.source)

    # 4. Handle DB operations that don't need full pipeline models
    if cfg.mode == "list":
        from reid.models.extractor import EmbeddingStore
        
        labels_summary = EmbeddingStore(cfg.db_path).list_labels()
        LOGGER.info("\n=== Registered Cats Summary ===")
        if not labels_summary:
            LOGGER.info("No cats registered in the database.")
        else:
            for label, count in labels_summary.items():
                LOGGER.info(f" - {label}: {count} embedding(s)")
        LOGGER.info("===============================\n")
        return


    elif cfg.mode == "delete":
        # Extract label argument from CLI overrides
        from reid.models.extractor import EmbeddingStore

        label_to_delete = None
        for arg in sys.argv[2:]:
            if arg.startswith("label="):
                label_to_delete = arg.split("=", 1)[1]
                break
        if not label_to_delete:
            LOGGER.error("Please specify the label to delete, e.g., 'reid delete label=Nabi'")
            return

        count = EmbeddingStore(cfg.db_path).delete_label(label_to_delete)
        LOGGER.info(f"Deleted {count} embedding(s) for label: {label_to_delete}")
        return


    elif cfg.mode == "migrate":
        extractor = build_extractor(cfg)
        cursor = extractor.store.conn.cursor()
        cursor.execute("SELECT label, image_path FROM embeddings")
        rows = cursor.fetchall()
        if not rows:
            LOGGER.info("No records found in database to migrate.")
            return

        LOGGER.info(f"Found {len(rows)} records. Verifying original files on disk...")
        valid_files = []
        for label, img_path in rows:
            if img_path and os.path.exists(img_path):
                valid_files.append((img_path, label))
            else:
                LOGGER.warning(f"Original file missing, skipping: {img_path}")

        if not valid_files:
            LOGGER.error("No original images exist on disk. Migration aborted.")
            return

        LOGGER.info(f"Migrating {len(valid_files)} embeddings using active model: {cfg.model_name}")
        
        # Clear database and re-register
        extractor.store.clear()
        
        from reid.utils import calculate_md5
        valid_registrations = []
        for img_path, img_label in valid_files:
            try:
                img_hash = calculate_md5(img_path)
                valid_registrations.append((img_path, img_label, img_hash))
            except Exception as e:
                LOGGER.error(f"Error calculating hash for {img_path}: {e}")

        # Call public batch registration method from extractor
        extractor.register_batch_images(valid_registrations)
        LOGGER.info("Migration completed successfully.")
        return


    # 5. Build components for inference modes
    detector = build_detector(cfg)
    extractor = build_extractor(cfg)
    matcher = build_matcher(cfg)
    
    # 6. Assemble Pipeline
    pipeline = ReIdModel(detector, extractor, matcher, cfg=cfg)

    if cfg.mode == "predict":
        pipeline.predict(source=cfg.source)
        
    elif cfg.mode == "export":
        extractor.export()
        
    elif cfg.mode == "register":
        source = ""
        if isinstance(cfg.source, (str, Path)) and os.path.exists(cfg.source):
            source = cfg.source
        elif os.path.isdir(cfg.dataset_path):
            source = cfg.dataset_path
        
        extractor.register(source=source, label=cfg.label)

    elif cfg.mode == "train":
        extractor.train()

    elif cfg.mode == "val":
        extractor.val(pipeline=pipeline)
    
    else:
        LOGGER.error(f"Unknown mode: {cfg.mode}")
        LOGGER.info("Available modes: predict, register, list, delete, migrate, train, val, export")


if __name__ == "__main__":
    main()
