import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import numpy as np

from backend.src.modules.monitoring import demo_video


class DemoVideoTests(unittest.TestCase):
    def test_failed_conversion_does_not_publish_partial_cache(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.mp4"
            source.touch()
            cached_video = root / "browser.mp4"
            temporary_video = root / "TrafficGaze_12_432-831-h264.tmp.mp4"

            capture = MagicMock()
            capture.isOpened.return_value = True
            capture.get.side_effect = lambda prop: {
                demo_video.cv2.CAP_PROP_FRAME_WIDTH: 4,
                demo_video.cv2.CAP_PROP_FRAME_HEIGHT: 4,
                demo_video.cv2.CAP_PROP_FPS: 30,
            }[prop]
            capture.read.side_effect = [(True, np.zeros((4, 4, 3), dtype=np.uint8)), (False, None)]

            probe = MagicMock()
            probe.get.return_value = 0
            probe.read.return_value = (False, None)

            writer = MagicMock()
            writer.isOpened.return_value = True
            writer.write.side_effect = lambda frame: temporary_video.write_bytes(b"partial")

            def create_writer(path, *args):
                Path(path).touch()
                return writer

            with (
                patch.object(demo_video, "DEFAULT_DRIVE_VIDEO", source),
                patch.object(demo_video, "BROWSER_VIDEO", cached_video),
                patch.object(demo_video.cv2, "VideoCapture", side_effect=[capture, probe]),
                patch.object(demo_video.cv2, "VideoWriter", side_effect=create_writer),
                patch.object(demo_video.cv2, "VideoWriter_fourcc", return_value=0),
            ):
                with self.assertRaisesRegex(RuntimeError, "转码结果无法解码"):
                    demo_video.get_browser_video()

            self.assertFalse(cached_video.exists())
            self.assertFalse(temporary_video.exists())
            capture.release.assert_called_once()
            writer.release.assert_called_once()
            probe.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
