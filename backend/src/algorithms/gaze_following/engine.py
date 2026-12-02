"""Server-side adapter for the bundled GazeFollower inference components."""

from __future__ import annotations

import sys
import time

import numpy as np

from backend.src.config.paths import (
    GAZE_FOLLOWER_FACE_MODEL,
    GAZE_FOLLOWER_MODEL,
    GAZE_FOLLOWER_ROOT,
)

CALIBRATION_FRAMES_PER_POINT = 20


class GazeFollowerEngine:
    """Runs GazeFollower model inference and per-session normalized calibration."""

    def __init__(self) -> None:
        for model_path in (GAZE_FOLLOWER_MODEL, GAZE_FOLLOWER_FACE_MODEL):
            if not model_path.is_file():
                raise FileNotFoundError(f"GazeFollower 模型不存在：{model_path}")

        source_root = str(GAZE_FOLLOWER_ROOT)
        if source_root not in sys.path:
            # GazeFollower is bundled as a sibling Python project, not published as a
            # dependency. Add its source root only when the backend loads the engine.
            sys.path.insert(0, source_root)

        from gazefollower.calibration.MultivariateRidgeCalibration import (
            MultivariateRidgeCalibration,
        )
        from gazefollower.calibration.CalibrationController import (
            CalibrationController,
        )
        from gazefollower.face_alignment.MediaPipeFaceAlignment import (
            MediaPipeFaceAlignment,
        )
        from gazefollower.filter.HeuristicFilter import HeuristicFilter
        from gazefollower.gaze_estimator.MGazeNetGazeEstimator import (
            MGazeNetGazeEstimator,
        )
        from gazefollower.misc.DefaultConfig import CalibrationMode

        self.face_alignment = MediaPipeFaceAlignment(
            model_path=str(GAZE_FOLLOWER_FACE_MODEL),
        )
        try:
            self.gaze_estimator = MGazeNetGazeEstimator(str(GAZE_FOLLOWER_MODEL))
        except Exception:
            self.face_alignment.release()
            raise
        self._calibration_type = MultivariateRidgeCalibration
        self.calibration = MultivariateRidgeCalibration()
        self.gaze_filter = HeuristicFilter()
        self._calibration_controller = CalibrationController(
            cali_mode=CalibrationMode.THIRTEEN_POINT,
            camera_pos=(0.0, 0.0),
            screen_size=np.array([1920, 1080]),
            physical_screen_size=None,
            eye_blink_threshold=10,
            cali_click_mode=False,
        )
        # 20 samples per point targets < 60 seconds at 10+ FPS; the UI also enforces a hard timeout.
        self._calibration_controller._n_frame_need_collect = CALIBRATION_FRAMES_PER_POINT
        self._calibrating = False
        self._calibration_complete = False
        self._last_fps = 0.0

    @property
    def calibrated(self) -> bool:
        return bool(self.calibration.has_calibrated)

    @property
    def calibrating(self) -> bool:
        return self._calibrating

    def begin_calibration(self) -> dict:
        self.calibration = self._calibration_type()
        self.gaze_filter = type(self.gaze_filter)()
        self.face_alignment.reset_filters()
        self._calibration_controller.new_session()
        self._calibrating = True
        self._calibration_complete = False
        target = self._calibration_target()
        if target is None:
            raise RuntimeError("GazeFollower 校准控制器未能生成起始目标")
        return target

    def cancel_calibration(self) -> None:
        self._calibration_controller.new_session()
        self._calibration_controller.calibrating = False
        self._calibrating = False
        self._calibration_complete = False
        self.face_alignment.reset_filters()

    def finish_calibration(self) -> dict:
        if self._calibrating or not self._calibration_complete:
            raise RuntimeError("请先完成 GazeFollower 的全部 13 个校准点")

        features = np.asarray(
            self._calibration_controller.feature_vectors, dtype=np.float32
        )
        labels = np.asarray(
            self._calibration_controller.label_vectors, dtype=np.float32
        )
        point_ids = np.asarray(
            self._calibration_controller.feature_ids, dtype=np.int32
        )
        if features.ndim != 3 or labels.ndim != 3 or point_ids.ndim != 3:
            raise ValueError("GazeFollower 校准数据不完整，请重新校准")
        n_points, n_frames, feature_dim = features.shape
        if n_points != 13 or n_frames == 0:
            raise ValueError("GazeFollower 校准数据不完整，请重新校准")

        features = features.reshape(n_points * n_frames, feature_dim)
        labels = labels.reshape(n_points * n_frames, 2)
        point_ids = point_ids.reshape(n_points * n_frames, 1)
        calibrated, mean_error, predictions = self.calibration.calibrate(
            features, labels, point_ids
        )
        if (
            not calibrated
            or not np.isfinite(mean_error)
            or predictions is None
            or not np.isfinite(predictions).all()
        ):
            self.calibration = self._calibration_type()
            raise RuntimeError("GazeFollower 视线校准拟合失败")

        fit_points = []
        for point_index in range(n_points):
            point_mask = point_ids[:, 0] == point_index
            if not point_mask.any():
                raise ValueError("GazeFollower 校准数据缺少目标点")
            fit_points.append({
                "index": point_index + 1,
                "target_x": float(np.mean(labels[point_mask, 0])),
                "target_y": float(np.mean(labels[point_mask, 1])),
                "predicted_x": float(np.mean(predictions[point_mask, 0])),
                "predicted_y": float(np.mean(predictions[point_mask, 1])),
            })
        self._calibration_controller.set_calibration_results(
            calibrated, mean_error, labels, predictions
        )
        self._calibration_controller.cali_model_fitted = True
        self._calibration_complete = False
        self.gaze_filter = type(self.gaze_filter)()
        return {"mean_error": float(mean_error), "points": fit_points}

    def process_frame(self, frame: np.ndarray) -> dict:
        started = time.perf_counter()
        face_info, gaze_info = self._estimate(frame)
        self._last_fps = 1.0 / max(time.perf_counter() - started, 1e-6)
        if self._calibrating and gaze_info is not None:
            self._calibration_controller.add_cali_feature(gaze_info, face_info)
        if self._calibrating and not self._calibration_controller.calibrating:
            self._calibrating = False
            self._calibration_complete = True

        calibration_target = self._calibration_target()
        face_detected = bool(face_info.status)
        if not face_detected:
            return {
                "status": "face_missing",
                "face_detected": False,
                "calibrated": self.calibrated,
                "normalized_x": None,
                "normalized_y": None,
                "fps": round(self._last_fps, 1),
                "calibration_target": calibration_target,
            }

        if not self.calibrated:
            return {
                "status": "uncalibrated",
                "face_detected": True,
                "calibrated": False,
                "normalized_x": None,
                "normalized_y": None,
                "fps": round(self._last_fps, 1),
                "calibration_target": calibration_target,
            }

        if gaze_info is None:
            return {
                "status": "unavailable",
                "face_detected": True,
                "calibrated": True,
                "normalized_x": None,
                "normalized_y": None,
                "fps": round(self._last_fps, 1),
                "calibration_target": None,
            }

        calibrated, point = self.calibration.predict(
            gaze_info.features, gaze_info.raw_gaze_coordinates
        )
        if not calibrated or point is None:
            return {
                "status": "unavailable",
                "face_detected": True,
                "calibrated": True,
                "normalized_x": None,
                "normalized_y": None,
                "fps": round(self._last_fps, 1),
                "calibration_target": None,
            }

        filtered = self.gaze_filter.filter_values(point)
        x, y = float(filtered[0]), float(filtered[1])
        if not np.isfinite(x) or not np.isfinite(y):
            return {
                "status": "unavailable",
                "face_detected": True,
                "calibrated": True,
                "normalized_x": None,
                "normalized_y": None,
                "fps": round(self._last_fps, 1),
                "calibration_target": None,
            }

        return {
            "status": "tracking",
            "face_detected": True,
            "calibrated": True,
            "normalized_x": x,
            "normalized_y": y,
            "fps": round(self._last_fps, 1),
            "calibration_target": None,
        }

    def reset(self) -> None:
        self.gaze_filter = type(self.gaze_filter)()
        self.face_alignment.reset_filters()

    def close(self) -> None:
        self.face_alignment.release()
        self.gaze_estimator.release()

    def _calibration_target(self) -> dict | None:
        controller = self._calibration_controller
        if not self._calibrating or not controller.calibrating:
            return None
        return {
            "x": float(controller.x),
            "y": float(controller.y),
            "index": int(controller._current_index),
            "total": int(controller.cali_mode.value),
            "progress": int(controller.progress),
        }

    def _estimate(self, frame: np.ndarray):
        face_info = self.face_alignment.detect(int(time.monotonic() * 1000), frame)
        if not face_info.status or not face_info.can_gaze_estimation:
            return face_info, None
        gaze_info = self.gaze_estimator.detect(frame, face_info)
        if (
            not gaze_info.status
            or gaze_info.features is None
            or not np.isfinite(np.asarray(gaze_info.features)).all()
        ):
            return face_info, None
        return face_info, gaze_info
