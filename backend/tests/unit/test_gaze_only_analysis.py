import threading
import time
import unittest
from unittest.mock import Mock

import numpy as np

from backend.src.modules.monitoring.service import AnalysisSession


class GazeOnlyAnalysisTests(unittest.TestCase):
    def test_native_capture_loop_sends_rgb_frames_only_to_gaze_engine(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :, 0] = 255

        class OneFrameCapture:
            def read(self):
                stop_event.set()
                return True, frame

        session = object.__new__(AnalysisSession)
        session.lock = threading.Lock()
        session.gaze_detector = Mock()
        session.gaze_detector.process_frame.return_value = {"status": "uncalibrated"}
        session._gaze_state = None
        session._gaze_capture_error = None
        stop_event = threading.Event()

        session._capture_gaze_frames(OneFrameCapture(), stop_event)

        processed_frame = session.gaze_detector.process_frame.call_args.args[0]
        self.assertEqual(processed_frame.shape, (480, 640, 3))
        self.assertEqual(processed_frame[0, 0].tolist(), [0, 0, 255])
        self.assertEqual(session._gaze_state, {"status": "uncalibrated"})

    def test_unloaded_session_processes_only_gaze_frames(self):
        gaze_result = {
            "status": "uncalibrated",
            "face_detected": True,
            "calibrated": False,
            "normalized_x": None,
            "normalized_y": None,
            "fps": 24.0,
            "calibration_target": {
                "x": 0.5,
                "y": 0.5,
                "index": 0,
                "total": 13,
                "progress": 10,
            },
        }
        gaze_detector = Mock()
        gaze_detector.calibrating = True
        gaze_detector.process_frame.return_value = gaze_result
        session = object.__new__(AnalysisSession)
        session.lock = threading.Lock()
        session.gaze_detector = gaze_detector
        session.blink_detector = None
        session.emotion_recognizer = None
        session.fatigue_detector = None
        session.started_at = time.monotonic()
        session.frames = 0
        session.face_frames = 0

        result = session.analyze(np.zeros((8, 12, 3), dtype=np.uint8))

        gaze_detector.process_frame.assert_called_once()
        self.assertEqual(result["gaze"], gaze_result)
        self.assertTrue(result["face_detected"])
        self.assertIsNone(result["emotion"])
        self.assertIsNone(result["pose"])
        self.assertIsNone(result["distraction_probability"])
        self.assertFalse(result["distraction"]["available"])
        self.assertEqual(session.frames, 1)
        self.assertEqual(session.face_frames, 1)

    def test_active_calibration_skips_loaded_non_gaze_detectors(self):
        gaze_result = {
            "status": "uncalibrated",
            "face_detected": True,
            "calibrated": False,
            "normalized_x": None,
            "normalized_y": None,
            "fps": 24.0,
            "calibration_target": None,
        }
        gaze_detector = Mock()
        gaze_detector.calibrating = True
        gaze_detector.process_frame.return_value = gaze_result
        session = object.__new__(AnalysisSession)
        session.lock = threading.Lock()
        session.gaze_detector = gaze_detector
        session.blink_detector = Mock(blink_count=0)
        session.emotion_recognizer = Mock()
        session.fatigue_detector = Mock()
        session.started_at = time.monotonic()
        session.frames = 0
        session.face_frames = 0

        result = session.analyze(np.zeros((8, 12, 3), dtype=np.uint8))

        gaze_detector.process_frame.assert_called_once()
        session.blink_detector.process_frame.assert_not_called()
        session.emotion_recognizer.predict.assert_not_called()
        session.fatigue_detector.process_frame.assert_not_called()
        self.assertEqual(result["gaze"], gaze_result)
        self.assertIsNone(result["emotion"])
        self.assertIsNone(result["pose"])
        self.assertIsNone(result["distraction_probability"])


if __name__ == "__main__":
    unittest.main()
