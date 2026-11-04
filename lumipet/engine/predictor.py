from abc import ABC, abstractmethod
from typing import Any, Optional, Union
from pathlib import Path
import numpy as np
import cv2
import time
from lumipet.core.config import get_config
from lumipet.stream.input import StreamLoader
from lumipet.utils.profiler import PipelineProfiler


class BasePredictor(ABC):
    """
    Abstract Base Class for all Predictors.
    Manages the inference loop over frames/sources, overlay rendering, and video saving.
    """

    def __init__(self, config: Optional[Any] = None) -> None:
        self.cfg = config or get_config()
        self.device = self.cfg.device
        self.model = None
        self.video_writer = None
        self.fps_ema = None
        self.loader: Optional[StreamLoader] = None
        self.streaming = False
        self.profiler = PipelineProfiler(enabled=getattr(self.cfg, "dev", True))

    def setup_model(self, model: Any) -> None:
        """Bind model to device and configure eval mode."""
        self.model = model
        if hasattr(self.model, 'to'):
            try:
                self.model.to(self.device)
            except (TypeError, AttributeError):
                # Exported models (ONNX/TensorRT) do not support .to()
                pass
        if hasattr(self.model, 'eval'):
            try:
                self.model.eval()
            except (TypeError, AttributeError):
                # Exported models do not support .eval()
                pass

    def __call__(self, source: Any, streaming: Optional[bool] = None,
                 save_path: Optional[Union[str, Path]] = None, on_frame: Optional[Any] = None) -> Any:
        return self.predict(source, save_path=save_path, on_frame=on_frame, streaming=streaming)

    def predict(self, source: Union[str, Path, int], save_path: Optional[Union[str, Path]] = None, on_frame: Optional[Any] = None, streaming: Optional[bool] = None) -> Any:
        """Perform predictions on single input or stream loader sources."""
        import os

        # Reset state/history for this specific run
        self.video_writer = None
        self.fps_ema = None
        if self.profiler:
            self.profiler.history = []
            self.profiler.current_frame = {stage: 0.0 for stage in self.profiler.stages}
            self.profiler.current_frame["total"] = 0.0

        # Identify source_name and timestamp
        source_str = str(source)
        if isinstance(source, int):
            source_name = f"webcam_{source}"
        else:
            source_name = os.path.splitext(os.path.basename(source_str))[0]
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        # Reset cache/state if the subclass supports it (e.g. ReIdPredictor)
        if hasattr(self, "reset"):
            self.reset()

        # Check if the source is a single image file path
        is_image_file = False
        if isinstance(source, (str, Path)):
            source_str = str(source)
            if os.path.isfile(source_str) and source_str.lower().endswith(('.png', '.jpg', '.jpeg')):
                is_image_file = True

        # 추적 여부는 설정이 아니라 소스 종류로 정한다. 영상·웹캠만 추적하고,
        # 단일 이미지와 픽셀 배열(등록·이미지 분석)은 순수 검출을 쓴다. 서로 무관한
        # 사진들을 추적기에 태우면 칼만 평활화로 박스가 직전 사진 쪽으로 끌려간다.
        #
        # 다만 상위 파이프라인이 영상 프레임을 ndarray 로 내려보내는 경우가 있다
        # (ReIdPredictor -> 검출기). 이때 하위 예측기가 자기 소스만 보면 영상인데도
        # 매번 순수 검출로 떨어지므로, 명시적으로 받은 지시가 소스 추론을 이긴다.
        if streaming is None:
            streaming = isinstance(source, (str, Path, int)) and not is_image_file
        self.streaming = streaming
        # from lumipet.utils import LOGGER
        # LOGGER.debug(f"{type(self).__name__} streaming={self.streaming}")

        # Setup resizable display window
        if self.cfg.show:
            cv2.namedWindow("Lumipet Re-ID", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Lumipet Re-ID", 1280, 720)

        # Execute single-frame inference if input is raw image pixels or a single image file path
        if not isinstance(source, (str, Path, int)) or is_image_file:
            if is_image_file:
                frame = cv2.imread(str(source))
                if frame is None:
                    raise ValueError(f"Could not read image file: {source}")
            else:
                frame = source

            res = self.predict_once(frame)

            # Draw overlay and show/save if Results object is returned
            do_save = self.cfg.save or (save_path is not None)
            if hasattr(res, 'boxes') and (self.cfg.show or do_save):
                annotated_frame = self.draw_overlay(res)

                if self.cfg.show and is_image_file:
                    cv2.imshow("Lumipet Re-ID", annotated_frame)
                    from lumipet.utils import LOGGER
                    LOGGER.info("Press 's' to save, 'q' to quit (no save).")
                    while True:
                        key = cv2.waitKey(0) & 0xFF
                        if key == ord('s'):
                            out_img_path = save_path or getattr(self.cfg, "save_path", "output_result.png") or "output_result.png"
                            cv2.imwrite(str(out_img_path), annotated_frame)
                            LOGGER.info(f"Saved prediction result to: {out_img_path}")
                            break
                        elif key == ord('q'):
                            break
                    cv2.destroyAllWindows()
                elif do_save:
                    from lumipet.utils import LOGGER
                    out_img_path = save_path or getattr(self.cfg, "save_path", "output_result.png") or "output_result.png"
                    cv2.imwrite(str(out_img_path), annotated_frame)
                    LOGGER.info(f"Saved prediction result to: {out_img_path}")


            if on_frame is not None:
                on_frame(1, 1, res)

            return res

        self.loader = StreamLoader(source)

        # Setup video writer output if save=True or save_path is provided
        do_save = self.cfg.save or (save_path is not None)
        if do_save:
            fps = self.loader.get_fps()
            w, h = self.loader.get_size()
            out_video_path = save_path or getattr(self.cfg, "save_path", "output.mp4") or "output.mp4"
            ext = os.path.splitext(str(out_video_path))[1].lower()
            video_fourcc = getattr(self.cfg, "video_fourcc", None)
            if video_fourcc:
                fourcc = cv2.VideoWriter_fourcc(*video_fourcc)
            elif ext == '.webm':
                fourcc = cv2.VideoWriter_fourcc(*'VP80')
            elif ext == '.avi':
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
            else:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(
                str(out_video_path), fourcc, fps, (w, h)
            )
            from lumipet.utils import LOGGER
            LOGGER.info(f"Saving results to: {out_video_path}")

        paused = False
        results_list = []
        results_list_break = False

        try:
            total_len = self.loader.get_len()
            for idx, (path, frame) in enumerate(self.loader):
                start_time = time.perf_counter()

                # 1. Run inference
                res = self.predict_once(frame)
                if res is not None:
                    results_list.append(res)

                annotated_frame = None
                if hasattr(res, 'boxes'):
                    annotated_frame = self.draw_overlay(res)

                # 2. Record processing execution time (excludes display waits and I/O)
                total_time_ms = (time.perf_counter() - start_time) * 1000.0
                self.profiler.commit_frame(total_time_ms)

                # 3. Post-processing visualization, saving, and GUI updates
                if annotated_frame is not None:
                    # Calculate FPS based on monotonic timers and actual processing time
                    current_fps = 1000.0 / max(total_time_ms, 1e-3)
                    if self.fps_ema is None:
                         self.fps_ema = current_fps
                    else:
                         self.fps_ema = 0.9 * self.fps_ema + 0.1 * current_fps

                    if self.cfg.show:
                        cv2.putText(annotated_frame, f"FPS: {self.fps_ema:.1f}", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        cv2.imshow("Lumipet Re-ID", annotated_frame)
                        key = cv2.waitKey(int(self.loader.get_fps())) & 0xFF
                        if key == ord('q'):
                            break
                        elif key == ord('p'):
                            paused = True

                        # Pause loop: keep window responsive, wait for 'p' (resume) or 'q' (quit)
                        while paused:
                            key2 = cv2.waitKey(50) & 0xFF
                            if key2 == ord('p'):
                                paused = False
                            elif key2 == ord('q'):
                                paused = False
                                results_list_break = True
                                break

                        if results_list_break:
                            break

                    # Write if save=True
                    if self.video_writer:
                        self.video_writer.write(annotated_frame)

                if on_frame is not None:
                    on_frame(idx + 1, total_len, res)

        finally:
            # Safe resource cleanup and reference deletion
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None
            if self.cfg.show:
                cv2.destroyAllWindows()
            if self.profiler and self.profiler.enabled:
                from lumipet.utils import LOGGER
                LOGGER.info("\n" + self.profiler.get_summary_string())
                self.profiler.save_csv(source_name, timestamp)


        return results_list

    def predict_once(self, im: Any) -> Any:
        """Execute single-item preprocess -> inference -> postprocess pipeline."""
        im_prepped = self.preprocess(im)
        preds = self.inference(im_prepped)
        results = self.postprocess(preds=preds, img=im_prepped, orig_img=im)
        return results

    @abstractmethod
    def preprocess(self, im: Any) -> Any:
        pass

    @abstractmethod
    def inference(self, im: Any) -> Any:
        pass

    @abstractmethod
    def postprocess(self, preds: Any, img: Any, orig_img: Any) -> Any:
        pass

    def draw_overlay(self, results: Any) -> np.ndarray:
        """Render detections and classifications using overlay Renderer."""
        from lumipet.stream.overlay import Renderer
        dev_mode = getattr(self.cfg, 'dev', True)
        renderer = Renderer(dev=dev_mode)
        return renderer.draw(results)
