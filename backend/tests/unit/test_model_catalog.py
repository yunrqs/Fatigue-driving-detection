"""``model_catalog`` 与 ``emotion.adapters`` 的单元测试。

不加载真实权重、不访问网络，全部用临时文件与假的 state_dict 构造。

运行方式（项目根目录）::

    python -m unittest backend.tests.unit.test_model_catalog -v
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.src.app.emotion import adapters
from backend.src.config import model_catalog


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.models = self.root / "models" / "emotion"
        self.models.mkdir(parents=True)
        self.selection = self.root / "outputs" / "model_selection.json"
        self.patches = [
            patch.object(model_catalog, "EMOTION_MODELS", self.models),
            patch.object(model_catalog, "SELECTION_FILE", self.selection),
            patch.object(model_catalog, "DEFAULT_EMOTION_MODEL", self.models / "default.pth"),
            patch.object(model_catalog, "MIN_MODEL_BYTES", 8),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def make(self, name: str, size: int = 16) -> Path:
        path = self.models / name
        path.write_bytes(b"x" * size)
        return path

    def test_list_options_filters_and_sorts(self):
        self.make("b.pth")
        self.make("a.pt")
        self.make("readme.txt")
        self.make("tiny.pth", size=4)
        options = model_catalog.list_options()
        self.assertEqual([item["file"] for item in options], ["a.pt", "b.pth", "tiny.pth"])
        self.assertEqual([item["available"] for item in options], [True, True, False])
        self.assertIn("size_label", options[0])

    def test_safe_path_accepts_plain_filename(self):
        self.make("ok.pth")
        resolved = model_catalog.safe_emotion_path("ok.pth")
        self.assertEqual(resolved, (self.models / "ok.pth").resolve())

    def test_safe_path_rejects_traversal_and_bad_suffix(self):
        self.make("ok.pth")
        for bad in ["../ok.pth", "sub/ok.pth", "sub\\ok.pth", "..", "",
                    "notes.txt", "missing.pth", "C:\\Windows\\win.ini", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    model_catalog.safe_emotion_path(bad)

    def test_safe_path_rejects_symlink_escape(self):
        outside = self.root / "outside.pth"
        outside.write_bytes(b"x" * 16)
        link = self.models / "escape.pth"
        try:
            os.symlink(str(outside), str(link))
        except (OSError, NotImplementedError):
            self.skipTest("当前环境不支持创建符号链接")
        with self.assertRaises(ValueError):
            model_catalog.safe_emotion_path("escape.pth")

    def test_selection_persists_and_falls_back(self):
        self.make("default.pth")
        self.make("a.pt")
        self.assertEqual(model_catalog.get_selection(), "default.pth")
        self.assertEqual(model_catalog.set_selection("a.pt"), "a.pt")
        self.assertEqual(json.loads(self.selection.read_text(encoding="utf-8"))["emotion"], "a.pt")
        self.assertEqual(model_catalog.get_selection(), "a.pt")
        self.assertEqual(model_catalog.selected_emotion_model().name, "a.pt")

        (self.models / "a.pt").unlink()
        self.assertEqual(model_catalog.get_selection(), "default.pth")

    def test_selection_falls_back_on_corrupt_file(self):
        self.make("default.pth")
        self.selection.parent.mkdir(parents=True, exist_ok=True)
        self.selection.write_text("not json", encoding="utf-8")
        self.assertEqual(model_catalog.get_selection(), "default.pth")

    def test_emotion_catalog_shape(self):
        self.make("default.pth")
        payload = model_catalog.emotion_catalog(session_active=True)
        self.assertEqual(payload["module"], "emotion")
        self.assertEqual(payload["current"], "default.pth")
        self.assertEqual(payload["default"], "default.pth")
        self.assertTrue(payload["session_active"])
        self.assertEqual(payload["applies"], "next_start")
        self.assertEqual(len(payload["options"]), 1)

    def test_resolve_emotion_model_follows_current_selection(self):
        self.make("default.pth")
        self.make("a.pt")
        model_catalog.set_selection("a.pt")
        self.assertEqual(model_catalog.resolve_emotion_model().name, "a.pt")

    def test_resolve_emotion_model_explicit_path_wins(self):
        self.make("default.pth")
        self.make("a.pt")
        model_catalog.set_selection("a.pt")
        explicit = self.root / "explicit.pth"
        explicit.write_bytes(b"x" * 16)
        self.assertEqual(model_catalog.resolve_emotion_model(explicit), explicit)
        self.assertEqual(model_catalog.resolve_emotion_model(str(explicit)), explicit)

    def test_resolve_emotion_model_falls_back_to_default(self):
        self.make("default.pth")
        self.assertEqual(model_catalog.resolve_emotion_model().name, "default.pth")


class AdapterDetectionTests(unittest.TestCase):
    def test_resemotenet_signature(self):
        state = {
            "fc4.weight": object(),
            "conv1.weight": SimpleNamespace(shape=(64, 3, 3, 3)),
        }
        self.assertEqual(adapters.detect_adapter(state), "resemotenet")

    def test_cnn_fallback_signature(self):
        self.assertEqual(
            adapters.detect_adapter({"conv1.0.weight": object()}), "cnn"
        )
        self.assertEqual(
            adapters.detect_adapter({
                "fc4.weight": object(),
                "conv1.weight": SimpleNamespace(shape=(64, 1, 3, 3)),
            }),
            "cnn",
        )

    def test_build_adapter_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                adapters.build_adapter(str(Path(tmp) / "missing.pth"))


if __name__ == "__main__":
    unittest.main()
