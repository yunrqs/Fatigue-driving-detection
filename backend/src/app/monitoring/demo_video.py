"""Prepare the local EyeCue clip in a codec supported by browser video elements."""
from pathlib import Path
import threading

import cv2

from backend.src.config.paths import DEFAULT_DRIVE_VIDEO, OUTPUTS_ROOT

BROWSER_VIDEO = OUTPUTS_ROOT / "dev" / "TrafficGaze_12_432-831-h264.mp4"
_conversion_lock = threading.Lock()


def get_browser_video() -> Path:
    with _conversion_lock:
        if not DEFAULT_DRIVE_VIDEO.is_file():
            raise FileNotFoundError(f"默认 EyeCue 演示视频不存在：{DEFAULT_DRIVE_VIDEO}")
        if (
            BROWSER_VIDEO.is_file()
            and BROWSER_VIDEO.stat().st_mtime_ns >= DEFAULT_DRIVE_VIDEO.stat().st_mtime_ns
        ):
            return BROWSER_VIDEO

        BROWSER_VIDEO.parent.mkdir(parents=True, exist_ok=True)
        temporary_video = BROWSER_VIDEO.with_name("TrafficGaze_12_432-831-h264.tmp.mp4")
        capture = cv2.VideoCapture(str(DEFAULT_DRIVE_VIDEO))
        writer = None
        frame_count = 0
        converted = False
        try:
            if not capture.isOpened():
                raise RuntimeError("无法读取默认 EyeCue 演示视频")
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = capture.get(cv2.CAP_PROP_FPS)
            if width <= 0 or height <= 0:
                raise RuntimeError("默认 EyeCue 演示视频尺寸无效")
            if fps <= 0:
                fps = 30.0
            writer = cv2.VideoWriter(
                str(temporary_video),
                cv2.CAP_MSMF,
                cv2.VideoWriter_fourcc(*"H264"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError("系统未提供 H.264 视频编码器，无法准备浏览器可播放的视频")
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(frame)
                frame_count += 1
            if frame_count == 0:
                raise RuntimeError("默认 EyeCue 演示视频没有可读取的画面")
            writer.release()
            writer = None
            probe = cv2.VideoCapture(str(temporary_video))
            try:
                code = int(probe.get(cv2.CAP_PROP_FOURCC))
                codec = "".join(chr((code >> (8 * index)) & 255) for index in range(4)).lower()
                if codec not in {"h264", "avc1"} or not probe.read()[0]:
                    raise RuntimeError("H.264 转码结果无法解码，不能在浏览器中播放")
            finally:
                probe.release()
            converted = True
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if temporary_video.exists():
                if converted:
                    temporary_video.replace(BROWSER_VIDEO)
                else:
                    temporary_video.unlink()

        return BROWSER_VIDEO
