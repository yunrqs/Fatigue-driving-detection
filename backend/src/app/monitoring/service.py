"""识别会话：调用共享情绪与眨眼算法。"""
from __future__ import annotations

import contextlib
import io
import threading
import time
from dataclasses import asdict

import cv2
import numpy as np

from backend.src.config import model_catalog
from backend.src.config.model_assets import resolve_face_predictor
from backend.src.app.gaze_following import (
    DistractionAssessor,
    EyeCueStream,
    GazeFollowerEngine,
)
from backend.src.app.bodyrecognition.phone_call import PhoneCallDetector
from backend.src.app.mind_wandering.fusion import AttentionEngine, FrameSample

# 情绪 -> 疲劳 的映射规则参数（与 BodyRecognitionConfig 相互独立的融合参数）。
# 情绪：FER-2013 七类中没有"困倦"，为每种情绪设定对疲劳的贡献权重，用加权分
# 近似困倦程度——低落/中性呆滞/强装愉悦类权重高，警觉/兴奋类权重低。
EMOTION_FATIGUE_WEIGHTS = {
    "angry": 0.1,
    "disgust": 0.1,
    "fear": 0.0,
    "happy": 0.7,
    "sad": 1.0,
    "surprise": 0.0,
    "neutral": 0.3,
}
EMOTION_DROWSY_SCORE_THRESHOLD = 0.5
EMOTION_DROWSY_SECONDS = 3.0
FATIGUE_SIGNAL_WEIGHTS = {
    "attention": 0.4,
    "body": 0.3,
    "emotion": 0.3,
}
FATIGUE_FUSION_THRESHOLD = 0.5


class AnalysisSession:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        # 模型加载（含可能数十秒的下载）用独立锁串行化，不占用分析锁。
        # 这样 start() 下载模型期间不会阻塞 analyze/health/reset。
        self._load_lock = threading.Lock()
        self.blink_detector = None
        self.emotion_recognizer = None
        self.fatigue_detector = None
        # 当前会话已加载的情绪权重文件名，用于判断选择是否变化。
        self._emotion_model_file = None
        # 人脸框与情绪 ROI 复用疲劳检测器的 dlib 检测结果，不再单独跑 Haar 级联。
        # 代际计数：close() 递增，用于放弃"关闭过程中加载完成"的陈旧模型。
        self._generation = 0
        self.started_at = time.monotonic()
        self.frames = 0
        self.face_frames = 0
        self._emotion_drowsy_start = None
        self.gaze_detector = None
        self._gaze_capture: cv2.VideoCapture | None = None
        self._gaze_capture_thread: threading.Thread | None = None
        self._gaze_capture_stop: threading.Event | None = None
        self._gaze_state: dict | None = None
        self._gaze_capture_error: str | None = None
        self.eyecue_stream: EyeCueStream | None = None
        self.eyecue_probability: float | None = None
        self.distraction = DistractionAssessor()
        self.phone_call_detector = PhoneCallDetector()
        # 走神/专注融合引擎：持有窗口缓冲、个体基线与状态机，必须按会话重置。
        self.attention = AttentionEngine()

    @property
    def ready(self) -> bool:
        return (
            self.blink_detector is not None
            and self.emotion_recognizer is not None
            and self.fatigue_detector is not None
            and self.gaze_detector is not None
        )

    @property
    def can_analyze(self) -> bool:
        return (
            self.gaze_detector is not None
            and (
                self._gaze_capture_thread is None
                or not self._gaze_capture_thread.is_alive()
            )
        )

    def start_gaze(self) -> None:
        with self.lock:
            if self.gaze_detector is None:
                self.gaze_detector = GazeFollowerEngine()
            if self._gaze_capture_thread is not None and self._gaze_capture_thread.is_alive():
                return
            if self._gaze_capture is not None:
                self._gaze_capture.release()

            capture = cv2.VideoCapture()
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            capture.set(cv2.CAP_PROP_FPS, 30)
            if not capture.open(0):
                capture.release()
                raise RuntimeError("无法打开默认摄像头，请检查摄像头连接或占用情况")

            self._gaze_state = None
            self._gaze_capture_error = None
            stop_event = threading.Event()
            thread = threading.Thread(
                target=self._capture_gaze_frames,
                args=(capture, stop_event),
                name="gaze-calibration-camera",
                daemon=True,
            )
            self._gaze_capture = capture
            self._gaze_capture_stop = stop_event
            self._gaze_capture_thread = thread
            thread.start()

    def _capture_gaze_frames(
        self,
        capture: cv2.VideoCapture,
        stop_event: threading.Event,
    ) -> None:
        failed_reads = 0
        while not stop_event.is_set():
            success, frame = capture.read()
            if not success or frame is None:
                failed_reads += 1
                if failed_reads >= 30:
                    with self.lock:
                        self._gaze_capture_error = "摄像头连续读取失败，请检查摄像头后重试"
                    return
                stop_event.wait(0.01)
                continue
            failed_reads = 0
            if frame.shape[1] != 640 or frame.shape[0] != 480:
                frame = cv2.resize(frame, (640, 480))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                with self.lock:
                    if self.gaze_detector is None:
                        return
                    self._gaze_state = self.gaze_detector.process_frame(frame)
            except Exception as exc:
                with self.lock:
                    self._gaze_capture_error = f"GazeFollower 摄像头分析失败：{exc}"
                return

    def get_gaze_state(self) -> dict | None:
        with self.lock:
            if self._gaze_capture_error:
                raise RuntimeError(self._gaze_capture_error)
            return {"gaze": dict(self._gaze_state)} if self._gaze_state else None

    def stop_gaze_capture(self, cancel_calibration: bool = False) -> None:
        capture = self._gaze_capture
        thread = self._gaze_capture_thread
        stop_event = self._gaze_capture_stop
        if stop_event is not None:
            stop_event.set()
        if capture is not None:
            capture.release()
        if thread is not None:
            thread.join(timeout=3)
            if thread.is_alive():
                raise RuntimeError("等待 GazeFollower 摄像头线程退出超时")
        with self.lock:
            self._gaze_capture = None
            self._gaze_capture_thread = None
            self._gaze_capture_stop = None
            self._gaze_state = None
            self._gaze_capture_error = None
            if cancel_calibration and self.gaze_detector is not None:
                self.gaze_detector.cancel_calibration()
                self.distraction.reset()

    def start(self) -> None:
        self.stop_gaze_capture()
        with self._load_lock:
            # 读取持久化的模型选择。选择变化时先释放旧模型再加载，使前端
            #「停止分析 -> 开始分析」即可生效；选择未变时不重复载入权重。
            model = model_catalog.selected_emotion_model()
            if self.ready and self._emotion_model_file == model.name:
                return
            if self.ready:
                self.close()
            # 记录进入加载时的代际，发布前若已被 close() 递增则丢弃模型。
            generation_at_start = self._generation
            gaze_detector = self.gaze_detector
            created_gaze_detector = gaze_detector is None
            if gaze_detector is None:
                gaze_detector = GazeFollowerEngine()
            from backend.src.app.blink_detection.blink_detector import BlinkDetector
            from backend.src.app.blink_detection.config import BlinkConfig
            from backend.src.app.emotion.use_model import EmotionRecognizer
            from backend.src.app.bodyrecognition.fatigue_detector import FatigueDetector
            from backend.src.app.bodyrecognition.config import BodyRecognitionConfig

            if not model.is_file():
                if created_gaze_detector:
                    gaze_detector.close()
                raise FileNotFoundError(f"情绪模型不存在：{model}")
            detector = None
            recognizer = None
            fatigue = None
            try:
                # dlib 关键点模型（OpenFace 疲劳检测依赖）不在版本库中，缺失时这里会自动
                # 下载并解压到 backend/models/dlib/，网络不可用则抛出带修复指引的错误。
                predictor_path = resolve_face_predictor()
                detector = BlinkDetector(BlinkConfig(mode="robust"))
                # 旧模块的 Unicode 输出在部分 Windows 控制台会报编码错误。
                with contextlib.redirect_stdout(io.StringIO()):
                    recognizer = EmotionRecognizer(str(model))
                fatigue = FatigueDetector(BodyRecognitionConfig(predictor_path=str(predictor_path)))
            except Exception:
                if detector is not None:
                    detector.close()
                if fatigue is not None:
                    fatigue.close()
                if created_gaze_detector:
                    gaze_detector.close()
                raise
            with self.lock:
                if self._generation != generation_at_start:
                    detector.close()
                    if fatigue is not None:
                        fatigue.close()
                    if created_gaze_detector:
                        gaze_detector.close()
                    raise RuntimeError("会话已关闭，放弃加载的模型")
                if self.gaze_detector is None:
                    self.gaze_detector = gaze_detector
                elif created_gaze_detector:
                    gaze_detector.close()
                self.blink_detector = detector
                self.emotion_recognizer = recognizer
                self.fatigue_detector = fatigue
                self._emotion_model_file = model.name
                self.started_at = time.monotonic()
                self.frames = 0
                self.face_frames = 0
                self._emotion_drowsy_start = None

    def close(self) -> None:
        """服务退出时释放 MediaPipe 模型资源。"""
        self.stop_gaze_capture(cancel_calibration=True)
        with self.lock:
            self._stop_eyecue()
            # 递增代际：使加载过程中被并发 close 的模型在发布前被识别为陈旧。
            self._generation += 1
            if self.blink_detector is not None:
                self.blink_detector.close()
            self.blink_detector = None
            self.emotion_recognizer = None
            self._emotion_model_file = None
            if self.fatigue_detector is not None:
                self.fatigue_detector.close()
            self.fatigue_detector = None
            if self.gaze_detector is not None:
                self.gaze_detector.close()
            self.gaze_detector = None
            self.phone_call_detector.reset()

    def reset(self) -> None:
        with self.lock:
            self._stop_eyecue()
            if self.blink_detector is not None:
                self.blink_detector.reset()
            if self.emotion_recognizer is not None and hasattr(self.emotion_recognizer, "history"):
                self.emotion_recognizer.history.clear()
            if self.fatigue_detector is not None:
                self.fatigue_detector.reset()
            if self.gaze_detector is not None:
                self.gaze_detector.reset()
            self.started_at = time.monotonic()
            self.frames = 0
            self.face_frames = 0
            self._emotion_drowsy_start = None
            self.attention.reset()
            self.distraction.reset()
            self.phone_call_detector.reset()

    def start_eyecue(self) -> dict:
        with self.lock:
            if not self.ready:
                raise RuntimeError("请先启动识别会话")
            if self.eyecue_stream is None:
                self.eyecue_stream = EyeCueStream()
            return dict(self.eyecue_stream.video_metadata)

    def stop_eyecue(self) -> None:
        with self.lock:
            self._stop_eyecue()

    def predict_eyecue(
        self,
        frame_indices: list[int],
        gaze_points: list[tuple[float, float]],
    ) -> dict:
        with self.lock:
            stream = self.eyecue_stream
        if stream is None:
            raise RuntimeError("EyeCue 推理尚未启动")
        prediction = stream.predict(frame_indices, gaze_points)
        with self.lock:
            if self.eyecue_stream is stream:
                self.eyecue_probability = prediction["probability"]
        return prediction

    def _stop_eyecue(self) -> None:
        if self.eyecue_stream is not None:
            self.eyecue_stream.close()
            self.eyecue_stream = None
        self.eyecue_probability = None

    def begin_gaze_calibration(self) -> dict:
        with self.lock:
            if self.gaze_detector is None:
                raise RuntimeError("请先启动 GazeFollower")
            target = self.gaze_detector.begin_calibration()
            self.distraction.reset()
            return target

    def finish_gaze_calibration(self) -> dict:
        with self.lock:
            if self.gaze_detector is None:
                raise RuntimeError("GazeFollower 尚未启动")
            return self.gaze_detector.finish_calibration()

    def cancel_gaze_calibration(self) -> None:
        self.stop_gaze_capture(cancel_calibration=True)

    def analyze(self, frame: np.ndarray, distraction_enabled: bool = False) -> dict:
        with self.lock:
            if self.gaze_detector is None:
                raise RuntimeError("识别模型尚未加载")
            if not self.ready or self.gaze_detector.calibrating:
                return self._analyze_gaze_only(frame)
            self.frames += 1
            blink = self.blink_detector.process_frame(frame)
            # 疲劳检测内部已用 dlib 检测人脸并输出裁剪后的 face_box；
            # 直接复用它做情绪 ROI，省掉一帧内的第二次灰度转换与 Haar 级联检测。
            fatigue = self.fatigue_detector.process_frame(frame)
            gaze = self.gaze_detector.process_frame(frame)
            face_box = fatigue.face_box
            emotion = None
            confidence = None
            probabilities = {}
            if face_box:
                x, y, w, h = face_box
                roi = frame[y:y + h, x:x + w]
                emotion, confidence, probabilities = self.emotion_recognizer.predict(roi)
            if blink.face_detected:
                self.face_frames += 1
            elapsed = max(time.monotonic() - self.started_at, 1.0)
            now = time.monotonic()
            phone_call_detected, phone_call_duration = self.phone_call_detector.update(
                fatigue.pose, now
            )
            if distraction_enabled:
                # 注意力与分心评估仅用于模拟驾驶视频播放期间。
                self.attention.feed(FrameSample(
                    t=now,
                    face=bool(blink.face_detected),
                    ear=blink.ear,
                    threshold=blink.threshold,
                    eye_closed=blink.state == "CLOSED",
                    blink=bool(blink.blink_detected),
                    emotion=emotion,
                    confidence=confidence,
                    probs=dict(probabilities) if probabilities else {},
                ))
                attention = self.attention.latest
            else:
                self.attention.reset()
                attention = None
            fatigue_flags = self._combine_fatigue(
                blink,
                fatigue,
                probabilities,
                self.eyecue_probability,
            )
            distraction = self.distraction.update(
                timestamp=now,
                gaze=gaze,
                pitch=fatigue.pitch,
                yaw=fatigue.yaw,
                attention=attention.as_dict() if attention is not None else None,
                enabled=distraction_enabled,
            )
            return {
                "frame_width": int(frame.shape[1]),
                "frame_height": int(frame.shape[0]),
                "face_detected": bool(blink.face_detected),
                "face_box": face_box,
                "ear": blink.ear,
                "threshold": blink.threshold,
                "eye_state": blink.state,
                "blink_detected": bool(blink.blink_detected),
                "blink_count": int(self.blink_detector.blink_count),
                "blink_rate_per_min": float(self.blink_detector.blink_count * 60.0 / elapsed),
                "valid_face_ratio": float(self.face_frames / self.frames),
                "emotion": emotion,
                "emotion_confidence": confidence,
                "emotion_probabilities": probabilities,
                "mar": fatigue.mar,
                "pitch": fatigue.pitch,
                "yaw": fatigue.yaw,
                "roll": fatigue.roll,
                "is_yawning": fatigue.is_yawning,
                "yawn_duration": fatigue.yawn_duration,
                "is_drowsy": fatigue.is_drowsy,
                "pose_drowsy": fatigue.pose_drowsy,
                "pose_lean_duration": fatigue.pose_lean_duration,
                "is_fatigued": fatigue_flags["is_fatigued"],
                "eye_drowsy": fatigue_flags["eye_drowsy"],
                "emotion_drowsy": fatigue_flags["emotion_drowsy"],
                "attention_drowsy": fatigue_flags["attention_drowsy"],
                "fatigue_fusion_score": fatigue_flags["fatigue_fusion_score"],
                "pose": asdict(fatigue.pose) if fatigue.pose is not None else None,
                "phone_call_detection_available": bool(
                    self.fatigue_detector.pose_available
                ),
                "phone_call_detected": phone_call_detected,
                "phone_call_duration_seconds": round(phone_call_duration, 2),
                "gaze": gaze,
                "distraction_probability": distraction["probability"],
                "distracted": distraction["distracted"],
                "distraction": distraction,
                # ---- 融合层新增，不改变以上既有字段的语义 ----
                "attention": attention.as_dict() if attention is not None else None,
                "attention_calibration": (
                    self.attention.calibration_progress(now)
                    if distraction_enabled else None
                ),
            }

    def _analyze_gaze_only(self, frame: np.ndarray) -> dict:
        gaze = self.gaze_detector.process_frame(frame)
        self.frames += 1
        if gaze["face_detected"]:
            self.face_frames += 1
        elapsed = max(time.monotonic() - self.started_at, 1.0)
        blink_count = int(getattr(self.blink_detector, "blink_count", 0))
        distraction = {
            "available": False,
            "probability": None,
            "distracted": False,
            "gaze_outside": False,
            "gaze_deviation_seconds": 0.0,
            "gaze_outside_ratio": 0.0,
            "fixation_stagnation": False,
            "head_pose_score": 0.0,
            "attention_state": "unknown",
        }
        return {
            "frame_width": int(frame.shape[1]),
            "frame_height": int(frame.shape[0]),
            "face_detected": bool(gaze["face_detected"]),
            "face_box": None,
            "ear": None,
            "threshold": None,
            "eye_state": "UNKNOWN",
            "blink_detected": False,
            "blink_count": blink_count,
            "blink_rate_per_min": float(blink_count * 60.0 / elapsed),
            "valid_face_ratio": float(self.face_frames / self.frames),
            "emotion": None,
            "emotion_confidence": None,
            "emotion_probabilities": {},
            "mar": None,
            "pitch": None,
            "yaw": None,
            "roll": None,
            "is_yawning": False,
            "yawn_duration": 0.0,
            "is_drowsy": False,
            "pose_drowsy": False,
            "pose_lean_duration": 0.0,
            "is_fatigued": False,
            "eye_drowsy": False,
            "emotion_drowsy": False,
            "attention_drowsy": False,
            "fatigue_fusion_score": 0.0,
            "pose": None,
            "phone_call_detection_available": bool(
                self.fatigue_detector is not None
                and self.fatigue_detector.pose_available
            ),
            "phone_call_detected": False,
            "phone_call_duration_seconds": 0.0,
            "gaze": gaze,
            "distraction_probability": None,
            "distracted": False,
            "distraction": distraction,
            "attention": None,
            "attention_calibration": None,
        }

    def _combine_fatigue(
        self, blink, fatigue, emotion_probabilities, eyecue_probability=None
    ) -> dict:
        """汇总各信号源，得到最终疲劳判定。

        EyeCue 注意力异常、眼部/肢体疲劳和情绪疲劳按权重融合；GazeFollower
        分心概率仍由独立判定通道处理，不混入疲劳布尔值。
        """
        # 眨眼：眼睛持续闭合（状态机 CLOSED 需连续多帧低 EAR，非单帧抖动）。
        eye_drowsy = bool(
            blink is not None and blink.face_detected and blink.state == "CLOSED"
        )
        # 打哈欠 + 肢体动作：FatigueDetector 内部已完成时长判定后置位。
        yawn_pose_drowsy = bool(fatigue is not None and fatigue.is_drowsy)

        now = time.monotonic()

        # 情绪 -> 疲劳：七类情绪概率按权重加权，加权分达到阈值且持续达时长后置位。
        emotion_score = (
            sum(
                emotion_probabilities.get(label, 0.0) * weight
                for label, weight in EMOTION_FATIGUE_WEIGHTS.items()
            )
            if emotion_probabilities
            else 0.0
        )
        if emotion_score >= EMOTION_DROWSY_SCORE_THRESHOLD:
            if self._emotion_drowsy_start is None:
                self._emotion_drowsy_start = now
            emotion_duration = now - self._emotion_drowsy_start
        else:
            self._emotion_drowsy_start = None
            emotion_duration = 0.0
        emotion_drowsy = emotion_duration >= EMOTION_DROWSY_SECONDS

        attention_strength = min(1.0, max(0.0, float(eyecue_probability or 0.0)))
        body_drowsy = eye_drowsy or yawn_pose_drowsy
        fatigue_fusion_score = (
            FATIGUE_SIGNAL_WEIGHTS["attention"] * attention_strength
            + FATIGUE_SIGNAL_WEIGHTS["body"] * float(body_drowsy)
            + FATIGUE_SIGNAL_WEIGHTS["emotion"] * float(emotion_drowsy)
        )
        is_fatigued = fatigue_fusion_score >= FATIGUE_FUSION_THRESHOLD
        return {
            "is_fatigued": is_fatigued,
            "eye_drowsy": eye_drowsy,
            "emotion_drowsy": emotion_drowsy,
            "attention_drowsy": attention_strength > 0.0,
            "fatigue_fusion_score": round(fatigue_fusion_score, 3),
        }
