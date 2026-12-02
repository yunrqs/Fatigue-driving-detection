"""Streaming adapter for the EyeCue checkpoint used during driving playback."""

from __future__ import annotations

import json
import math
import queue
import subprocess
import threading

import cv2

from backend.src.config.paths import (
    DEFAULT_DRIVE_VIDEO,
    EYECUE_CHECKPOINT,
    EYECUE_LIVE_SCRIPT,
    EYECUE_PYTHON,
    EYECUE_ROOT,
)

CLIP_LENGTH = 8
EYE_CUE_WIDTH = 960
EYE_CUE_HEIGHT = 720
MODEL_READY_TIMEOUT_SECONDS = 300


class EyeCueStream:
    def __init__(self) -> None:
        for required_path in (EYECUE_PYTHON, EYECUE_LIVE_SCRIPT, EYECUE_CHECKPOINT):
            if not required_path.is_file():
                raise FileNotFoundError(f"EyeCue 运行文件不存在：{required_path}")
        if not DEFAULT_DRIVE_VIDEO.is_file():
            raise FileNotFoundError(f"EyeCue 驾驶视频不存在：{DEFAULT_DRIVE_VIDEO}")

        capture = cv2.VideoCapture(str(DEFAULT_DRIVE_VIDEO))
        if not capture.isOpened():
            raise OSError(f"无法读取 EyeCue 驾驶视频：{DEFAULT_DRIVE_VIDEO}")
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0 or frame_count < CLIP_LENGTH:
                raise ValueError(f"EyeCue 驾驶视频帧率或帧数无效：{DEFAULT_DRIVE_VIDEO}")
        finally:
            capture.release()

        self.video_metadata = {
            "fps": float(fps),
            "frame_count": frame_count,
            "width": EYE_CUE_WIDTH,
            "height": EYE_CUE_HEIGHT,
        }
        self._lock = threading.Lock()
        self.process = subprocess.Popen(
            [
                str(EYECUE_PYTHON),
                str(EYECUE_LIVE_SCRIPT),
                "--stream",
                "--checkpoint",
                str(EYECUE_CHECKPOINT),
                "--device",
                "cpu",
            ],
            cwd=EYECUE_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        if self.process.stdout is None or self.process.stdin is None:
            self.close()
            raise RuntimeError("无法建立 EyeCue 推理进程的标准输入/输出")

        ready_lines: queue.Queue[str] = queue.Queue(maxsize=1)

        def read_ready_line() -> None:
            assert self.process.stdout is not None
            ready_lines.put(self.process.stdout.readline())

        threading.Thread(target=read_ready_line, daemon=True).start()
        try:
            ready_line = ready_lines.get(timeout=MODEL_READY_TIMEOUT_SECONDS)
        except queue.Empty as error:
            self.close()
            raise TimeoutError("EyeCue 模型加载超过 5 分钟") from error
        if not ready_line:
            return_code = self.process.poll()
            self.close()
            raise RuntimeError(
                f"EyeCue 模型加载失败，推理进程退出码：{return_code}"
            )
        try:
            ready = json.loads(ready_line)
        except json.JSONDecodeError as error:
            self.close()
            raise RuntimeError(f"EyeCue 返回了无效的就绪消息：{ready_line.strip()}") from error
        if not ready.get("ready"):
            self.close()
            raise RuntimeError(f"EyeCue 模型未就绪：{ready}")

    def predict(
        self, frame_indices: list[int], gaze_points: list[tuple[float, float]]
    ) -> dict:
        if len(frame_indices) != CLIP_LENGTH or len(gaze_points) != CLIP_LENGTH:
            raise ValueError(f"EyeCue 推理必须提供 {CLIP_LENGTH} 组视频帧与注视点")
        if any(index < 0 or index >= self.video_metadata["frame_count"] for index in frame_indices):
            raise ValueError("EyeCue 视频帧索引超出视频范围")
        if any(right <= left for left, right in zip(frame_indices, frame_indices[1:])):
            raise ValueError("EyeCue 视频帧索引必须严格递增")
        for x, y in gaze_points:
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("EyeCue 注视点坐标必须是有限数值")
            if not (0 <= x < EYE_CUE_WIDTH and 0 <= y < EYE_CUE_HEIGHT):
                raise ValueError("EyeCue 注视点坐标超出视频范围")

        request = {
            "video_path": str(DEFAULT_DRIVE_VIDEO),
            "start_frame": frame_indices[0],
            "frame_indices": frame_indices,
            "gaze_points": gaze_points,
        }
        with self._lock:
            if self.process.poll() is not None:
                raise RuntimeError(f"EyeCue 推理进程已退出：{self.process.returncode}")
            assert self.process.stdin is not None
            assert self.process.stdout is not None
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            result_line = self.process.stdout.readline()
        if not result_line:
            raise RuntimeError("EyeCue 推理进程意外关闭了输出")
        try:
            result = json.loads(result_line)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"EyeCue 返回了无效推理结果：{result_line.strip()}") from error
        if "error" in result:
            raise RuntimeError(f"EyeCue 推理失败：{result['error']}")
        probability = result.get("probability")
        if not isinstance(probability, (int, float)) or not math.isfinite(probability):
            raise RuntimeError(f"EyeCue 返回了无效分心概率：{probability}")
        if not 0.0 <= probability <= 1.0:
            raise RuntimeError(f"EyeCue 分心概率超出 [0, 1]：{probability}")
        return {
            "probability": float(probability),
            "start_frame": int(result["start_frame"]),
            "end_frame": int(result["end_frame"]),
        }

    def close(self) -> None:
        process = getattr(self, "process", None)
        if process is None or process.poll() is not None:
            return
        with self._lock:
            if process.poll() is None:
                try:
                    if process.stdin is not None:
                        process.stdin.write(json.dumps({"command": "quit"}) + "\n")
                        process.stdin.flush()
                        process.stdin.close()
                    process.wait(timeout=10)
                except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
