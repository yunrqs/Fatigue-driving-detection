import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.src.modules.monitoring.service import AnalysisSession


class FatigueFusionTests(unittest.TestCase):
    def setUp(self):
        self.session = object.__new__(AnalysisSession)
        self.session._emotion_drowsy_start = None
        self.blink = SimpleNamespace(face_detected=True, state="OPEN")
        self.fatigue = SimpleNamespace(is_drowsy=False)

    def test_eyecue_alone_does_not_trigger_fatigue(self):
        result = self.session._combine_fatigue(
            self.blink,
            self.fatigue,
            {},
            1.0,
        )

        self.assertEqual(result["fatigue_fusion_score"], 0.4)
        self.assertFalse(result["is_fatigued"])

    def test_eyecue_and_body_signals_combine_to_trigger_fatigue(self):
        self.fatigue.is_drowsy = True
        result = self.session._combine_fatigue(
            self.blink,
            self.fatigue,
            {},
            0.5,
        )

        self.assertEqual(result["fatigue_fusion_score"], 0.5)
        self.assertTrue(result["attention_drowsy"])
        self.assertTrue(result["is_fatigued"])

    def test_eyecue_and_sustained_emotion_signals_combine(self):
        self.session._emotion_drowsy_start = 0.0
        with patch("backend.src.modules.monitoring.service.time.monotonic", return_value=4.0):
            result = self.session._combine_fatigue(
                self.blink,
                self.fatigue,
                {"sad": 1.0},
                0.5,
            )

        self.assertTrue(result["emotion_drowsy"])
        self.assertTrue(result["is_fatigued"])
        self.assertEqual(result["fatigue_fusion_score"], 0.5)


if __name__ == "__main__":
    unittest.main()
