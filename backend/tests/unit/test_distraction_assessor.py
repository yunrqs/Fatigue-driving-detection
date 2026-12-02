import unittest

from backend.src.algorithms.gaze_following.distraction import DistractionAssessor


def gaze(x, y, calibrated=True):
    return {
        "status": "tracking" if calibrated else "uncalibrated",
        "calibrated": calibrated,
        "normalized_x": x if calibrated else None,
        "normalized_y": y if calibrated else None,
    }


class DistractionAssessorTests(unittest.TestCase):
    def test_unavailable_until_gaze_is_calibrated(self):
        result = DistractionAssessor().update(0.0, gaze(None, None, False), None, None, None)

        self.assertFalse(result["available"])
        self.assertIsNone(result["probability"])
        self.assertFalse(result["distracted"])

    def test_sustained_peripheral_gaze_triggers_distraction(self):
        assessor = DistractionAssessor()
        result = None
        for timestamp in (0.0, 0.75, 1.5, 2.25, 3.0):
            result = assessor.update(timestamp, gaze(0.05, 0.2), None, None, None)

        self.assertTrue(result["available"])
        self.assertTrue(result["distracted"])
        self.assertGreaterEqual(result["gaze_deviation_seconds"], 3.0)
        self.assertGreaterEqual(result["probability"], 0.0)
        self.assertLessEqual(result["probability"], 100.0)

    def test_cognitive_distraction_starts_at_sixty_percent(self):
        assessor = DistractionAssessor()
        result = None
        for step in range(8):
            result = assessor.update(
                step * 0.4,
                gaze(0.05 if step % 2 == 0 else 0.95, 0.5),
                None,
                None,
                None,
            )
            if step == 5:
                self.assertLess(result["probability"], 60.0)
                self.assertFalse(result["distracted"])
            if step == 6:
                self.assertEqual(result["probability"], 60.0)
                self.assertFalse(result["distracted"])

        self.assertGreater(result["probability"], 60.0)
        self.assertTrue(result["distracted"])

    def test_attention_signal_is_fused_without_marking_center_gaze_distracted(self):
        attention = {"state": "spontaneous_mw", "confidence": 1.0}
        result = DistractionAssessor().update(0.0, gaze(0.5, 0.5), None, None, attention)

        self.assertFalse(result["distracted"])
        self.assertEqual(result["attention_state"], "spontaneous_mw")
        self.assertEqual(result["probability"], 5.0)

    def test_peripheral_fixation_requires_full_minimum_window(self):
        assessor = DistractionAssessor()
        results = [
            assessor.update(timestamp, gaze(0.05, 0.2), None, None, None)
            for timestamp in (0.0, 0.5, 1.0, 1.5)
        ]

        self.assertFalse(results[-2]["fixation_stagnation"])
        self.assertTrue(results[-1]["fixation_stagnation"])

    def test_long_gaze_gap_restarts_outside_duration(self):
        assessor = DistractionAssessor()
        assessor.update(0.0, gaze(0.05, 0.2), None, None, None)

        result = assessor.update(2.0, gaze(0.05, 0.2), None, None, None)

        self.assertEqual(result["gaze_deviation_seconds"], 0.0)
        self.assertFalse(result["distracted"])

    def test_disabled_assessment_clears_history_and_returns_unavailable(self):
        assessor = DistractionAssessor()
        assessor.update(0.0, gaze(0.05, 0.2), None, None, None)

        disabled = assessor.update(
            1.0, gaze(0.05, 0.2), None, None, None, enabled=False,
        )
        resumed = assessor.update(1.5, gaze(0.05, 0.2), None, None, None)

        self.assertFalse(disabled["available"])
        self.assertIsNone(disabled["probability"])
        self.assertEqual(resumed["gaze_deviation_seconds"], 0.0)


if __name__ == "__main__":
    unittest.main()
