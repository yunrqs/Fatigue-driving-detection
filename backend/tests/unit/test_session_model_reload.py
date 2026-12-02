"""``AnalysisSession.start()`` 的模型选择重载逻辑。

用桩替换所有重量级资源（dlib / MediaPipe / 情绪权重），不加载真实模型，
也不访问网络。验证「选择变化才重载、未变化跳过、reset 不清空记录」。
"""
from __future__ import annotations

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from backend.src.app.monitoring.service import AnalysisSession
from backend.src.config import model_catalog


class SessionModelReloadTests(unittest.TestCase):
    def test_start_reloads_only_when_selection_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_a = Path(tmp) / "a.pth"
            model_b = Path(tmp) / "b.pth"
            model_a.write_bytes(b"x")
            model_b.write_bytes(b"x")

            with ExitStack() as stack:
                stack.enter_context(patch(
                    "backend.src.app.monitoring.service.resolve_face_predictor",
                    return_value=Path(tmp) / "fake.dat",
                ))
                stack.enter_context(patch(
                    "backend.src.app.blink_detection.config.BlinkConfig"
                ))
                stack.enter_context(patch(
                    "backend.src.app.blink_detection.blink_detector.BlinkDetector"
                ))
                recognizer_cls = stack.enter_context(patch(
                    "backend.src.app.emotion.use_model.EmotionRecognizer"
                ))
                stack.enter_context(patch(
                    "backend.src.app.bodyrecognition.config.BodyRecognitionConfig"
                ))
                stack.enter_context(patch(
                    "backend.src.app.bodyrecognition.fatigue_detector.FatigueDetector"
                ))
                stack.enter_context(patch.object(
                    model_catalog, "selected_emotion_model",
                    side_effect=[model_a, model_b, model_b, model_a],
                ))

                session = AnalysisSession()
                session.start()
                self.assertTrue(session.ready)
                self.assertEqual(session._emotion_model_file, "a.pth")
                self.assertEqual(recognizer_cls.call_count, 1)

                # 选择变化：释放旧模型并重新加载。
                session.start()
                self.assertEqual(session._emotion_model_file, "b.pth")
                self.assertEqual(recognizer_cls.call_count, 2)

                # 选择未变：不重复加载 321 MB 权重。
                session.start()
                self.assertEqual(session._emotion_model_file, "b.pth")
                self.assertEqual(recognizer_cls.call_count, 2)

                # 统计重置不应清空已加载模型记录。
                session.reset()
                self.assertEqual(session._emotion_model_file, "b.pth")

                session.start()
                self.assertEqual(session._emotion_model_file, "a.pth")
                self.assertEqual(recognizer_cls.call_count, 3)

                session.close()
                self.assertIsNone(session._emotion_model_file)
                self.assertFalse(session.ready)


if __name__ == "__main__":
    unittest.main()
