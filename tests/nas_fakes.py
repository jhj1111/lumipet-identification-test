"""lumipet_nas 테스트용 가짜 ReID. 실제 ReID 파사드와 같은 시그니처를 기록형으로 구현한다."""

from pathlib import Path
from types import SimpleNamespace

# 환경값(NAS 주소 · 경로 · 카메라 패턴)은 커밋하지 않는다. 테스트는 예시 파일을 기준으로 삼아
# .env.example 이 항상 그대로 쓸 수 있는 상태인지도 함께 검증한다.
EXAMPLE_ENV = str(Path(__file__).resolve().parents[1] / ".env.example")


def example_settings():
    from lumipet_nas.settings import load_settings
    return load_settings(env_file=EXAMPLE_ENV)


class FakeReID:
    def __init__(self, reject=(), predict_frames=0, predict_error=None):
        self.calls = []
        self.db = {}            # raw_path -> label
        self.reject = set(reject)
        self.predict_frames = predict_frames
        self.predict_error = predict_error
        self.cfg = SimpleNamespace(
            extractor_weights="weights/ci_15.pth", detector_weights="weights/yolo26n.pt",
            db_path="embeddings/ci_15.db", threshold=0.15, threshold_candidate=0.7,
            threshold_lock=0.85, threshold_hysteresis=0.55, device="cpu",
            matcher_type="faiss", matcher_index_type="flat", k=3, faiss_nlist=32, faiss_nprobe=4,
            faiss_hnsw_m=32, faiss_min_ivf_vectors=100, identity_threshold_ratio=0.8,
        )

    def register_files(self, items):
        self.calls.append(("register_files", list(items)))
        out = {}
        for path, label in items:
            if any(r in path for r in self.reject):
                out[path] = "rejected"
            else:
                self.db[path] = label
                out[path] = "registered"
        return out

    def delete_image(self, path):
        self.calls.append(("delete_image", path))
        return self.db.pop(path, None) is not None

    def move_image(self, old_path, new_path, label):
        self.calls.append(("move_image", old_path, new_path, label))
        if old_path in self.db:
            self.db.pop(old_path)
            self.db[new_path] = label
            return True
        return new_path in self.db

    def reload(self):
        self.calls.append(("reload",))

    def identities(self):
        return [SimpleNamespace(label=l) for l in sorted(set(self.db.values()))]

    def predict(self, source=None, streaming=None, save_path=None, on_frame=None):
        self.calls.append(("predict", source, save_path))
        if self.predict_error is not None:
            raise self.predict_error
        if save_path is not None:
            with open(save_path, "wb") as f:
                f.write(b"video")
        if on_frame is not None:
            from lumipet.core.types import Results
            import numpy as np
            for i in range(self.predict_frames):
                on_frame(i + 1, self.predict_frames, Results(orig_img=np.zeros((2, 2, 3), np.uint8), path=""))
        return []

    def names(self):
        return [c[0] for c in self.calls]
