from lumipet.core.config import get_config
from lumipet.models import YoloModel
from lumipet.models.matcher.knn import KnnMatcher
from lumipet.models.matcher.faiss import FaissMatcher

def build_detector(cfg=None):
    cfg = cfg or get_config()
    return YoloModel(model_path=cfg.detector_weights, cfg=cfg)

def build_extractor(cfg=None):
    cfg = cfg or get_config()
    from lumipet.models.extractor.mega_descriptor.model import MegaDesExtractorModel
    return MegaDesExtractorModel(model_path=cfg.extractor_weights, model_name=cfg.model_name, cfg=cfg)

def build_matcher(cfg=None):
    cfg = cfg or get_config()
    if cfg.matcher_type == "faiss":
        return FaissMatcher(threshold=cfg.threshold, cfg=cfg)
    else:
        return KnnMatcher(k=cfg.k, threshold=cfg.threshold, cfg=cfg)
