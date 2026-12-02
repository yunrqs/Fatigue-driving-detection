import sys
import unittest
from unittest.mock import Mock

import numpy as np

from backend.src.algorithms.gaze_following.engine import GazeFollowerEngine
from backend.src.config.paths import GAZE_FOLLOWER_ROOT

if str(GAZE_FOLLOWER_ROOT) not in sys.path:
    sys.path.insert(0, str(GAZE_FOLLOWER_ROOT))

from gazefollower.calibration.CalibrationController import CalibrationController
from gazefollower.calibration.MultivariateRidgeCalibration import (
    MultivariateRidgeCalibration,
)
from gazefollower.misc.DefaultConfig import CalibrationMode
from gazefollower.misc.FaceInfo import FaceInfo
from gazefollower.misc.GazeInfo import GazeInfo


class IdentityFilter:
    def filter_values(self, values):
        return values


class GazeCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.engine = object.__new__(GazeFollowerEngine)
        self.engine._calibration_type = MultivariateRidgeCalibration
        self.engine.calibration = MultivariateRidgeCalibration()
        self.engine.gaze_filter = IdentityFilter()
        self.engine.face_alignment = Mock()
        self.engine._calibration_controller = CalibrationController(
            cali_mode=CalibrationMode.THIRTEEN_POINT,
            camera_pos=(0.0, 0.0),
            screen_size=np.array([1920, 1080]),
            physical_screen_size=None,
            eye_blink_threshold=10,
            cali_click_mode=False,
        )
        self.engine._calibration_controller._prepare_time = 0
        self.engine._calibration_controller._n_frame_need_collect = 1
        self.engine._calibration_controller._wait_time = 0
        self.engine._calibrating = False
        self.engine._calibration_complete = False
        self.engine._last_fps = 0.0
        self.frame = np.zeros((2, 2, 3), dtype=np.uint8)
        self.face_info = FaceInfo(
            status=True,
            can_gaze_estimation=True,
            left_eye_openness=20,
            right_eye_openness=20,
        )
        self.engine._estimate = Mock()

    def _set_features(self, index):
        self.engine._estimate.return_value = (
            self.face_info,
            GazeInfo(
                features=np.asarray([index, index * index, 1.0], dtype=np.float32),
                raw_gaze_coordinates=np.asarray([0.5, 0.5], dtype=np.float32),
                status=True,
            ),
        )

    def test_native_auto_thirteen_point_controller_drives_sampling_and_fit(self):
        target = self.engine.begin_calibration()
        self.assertEqual((target["index"], target["total"]), (0, 13))
        self.assertAlmostEqual(target["x"], 0.5)
        self.assertAlmostEqual(target["y"], 0.5)

        observed_targets = []
        for index in range(14):
            target = self.engine._calibration_target()
            observed_targets.append(target["index"])
            self._set_features(index)
            self.engine.process_frame(self.frame)

        self.engine.process_frame(self.frame)
        self.assertEqual(observed_targets, list(range(14)))
        self.assertTrue(self.engine._calibration_complete)
        fit = self.engine.finish_calibration()
        self.assertTrue(np.isfinite(fit["mean_error"]))
        self.assertEqual(len(fit["points"]), 13)
        self.assertEqual(fit["points"][0]["index"], 1)
        self.assertIn("predicted_x", fit["points"][0])
        self.assertTrue(self.engine.calibrated)


if __name__ == "__main__":
    unittest.main()
