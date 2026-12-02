"""离线提特征脚本必须跟随界面当前选择，避免与线上会话的模型分叉。

线上 ``AnalysisSession.start()`` 用 ``model_catalog.selected_emotion_model()``；
``extract_features.py`` 产出的 ``prob_*`` 列是走神分类器的输入。两者若用了
不同权重，概率分布漂移不会报错，只会静默降精度——这里把契约钉死。

运行方式（项目根目录）::

    python -m unittest backend.tests.unit.test_offline_model_alignment -v
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.src.app.mind_wandering.features import extract_features
from backend.src.config import model_catalog


class OfflineModelAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.models = self.root / "emotion"
        self.models.mkdir()
        self.default = self.models / "default.pth"
        self.chosen = self.models / "chosen.pth"
        self.default.write_bytes(b"x" * 16)
        self.chosen.write_bytes(b"x" * 16)
        self.selection = self.root / "model_selection.json"
        self.selection.write_text(
            json.dumps({"emotion": "chosen.pth"}) + "\n", encoding="utf-8"
        )
        self.manifest = self.root / "manifest.csv"
        self.manifest.write_text(
            "video_path,probe_time_sec,subject_id\n", encoding="utf-8"
        )
        self.output = self.root / "features.csv"
        self.patches = [
            patch.object(model_catalog, "EMOTION_MODELS", self.models),
            patch.object(model_catalog, "SELECTION_FILE", self.selection),
            patch.object(model_catalog, "DEFAULT_EMOTION_MODEL", self.default),
            patch.object(model_catalog, "MIN_MODEL_BYTES", 8),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def run_main(self, extra_args: list[str]) -> str:
        """跑一次 main()，空 manifest 保证不加载真实权重/视频。"""
        argv = ["extract_features", "--manifest", str(self.manifest),
                "--output", str(self.output), *extra_args]
        empty = pd.DataFrame(columns=["video_path", "probe_time_sec", "subject_id"])
        buffer = io.StringIO()
        with patch("sys.argv", argv), \
             patch.object(extract_features.pd, "read_csv", return_value=empty), \
             contextlib.redirect_stdout(buffer), \
             contextlib.redirect_stderr(io.StringIO()):
            extract_features.main()
        return buffer.getvalue()

    def test_default_flag_is_none_so_selection_is_used(self):
        args = extract_features.build_parser().parse_args(["--manifest", "dummy.csv"])
        self.assertIsNone(args.emotion_model)

    def test_main_uses_current_selection_without_explicit_flag(self):
        log = self.run_main([])
        self.assertIn("chosen.pth", log)
        self.assertNotIn("default.pth", log)
        self.assertTrue(self.output.is_file())

    def test_main_explicit_flag_overrides_selection(self):
        log = self.run_main(["--emotion-model", str(self.default)])
        self.assertIn("default.pth", log)
        self.assertNotIn("chosen.pth", log)

    def test_main_rejects_missing_model(self):
        missing = self.root / "missing.pth"
        with self.assertRaises(SystemExit):
            self.run_main(["--emotion-model", str(missing)])

    def test_recognizer_default_follows_selection(self):
        # EmotionRecognizer 不传参时也应与线上一致，不加载固定默认权重。
        from backend.src.app.emotion.use_model import EmotionRecognizer
        captured = {}

        def fake_build(path, device):
            captured["path"] = str(path)
            return type("Stub", (), {"name": "stub", "preprocess": lambda s, x: x})()

        with patch("backend.src.app.emotion.use_model.build_adapter", side_effect=fake_build):
            recognizer = EmotionRecognizer()
        self.assertEqual(Path(captured["path"]).name, "chosen.pth")
        self.assertEqual(recognizer.backend, "stub")


if __name__ == "__main__":
    unittest.main()
