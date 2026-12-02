"""基于 dlib 68 点关键点的疲劳驾驶检测器。

移植自 OpenFace 项目的疲劳检测示例（打哈欠 + 头部姿态），对外只暴露
:class:`FatigueDetector`，上层每次调用 ``process_frame(frame)`` 得到一个
:class:`FatigueResult`。
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import dlib

from backend.src.algorithms.bodyrecognition.body_pose import BodyPoseDetector
from backend.src.algorithms.bodyrecognition.config import BodyRecognitionConfig
from backend.src.algorithms.bodyrecognition.landmarks import head_pose, mouth_aspect_ratio
from backend.src.algorithms.bodyrecognition.types import FatigueResult
from backend.src.config.model_assets import resolve_face_predictor


class FatigueDetector:
    """疲劳驾驶检测器：打哈欠（MAR）+ 头部姿态角（pitch/yaw/roll）。

    打哈欠判定使用连续张嘴时长：MAR 持续超过 ``mar_threshold`` 达到
    ``yawn_seconds`` 后置位 ``is_drowsy``。
    """

    def __init__(self, config: Optional[BodyRecognitionConfig] = None):
        self.config = config if config is not None else BodyRecognitionConfig()
        # 模型可能不在版本库里（backend/models/ 被 .gitignore 忽略），
        # 这里统一走解析器：本地命中即用，缺失时自动下载，失败时给出可操作提示。
        self.predictor_path = resolve_face_predictor(self.config.predictor_path)
        self.detector = dlib.get_frontal_face_detector()
        try:
            self.predictor = dlib.shape_predictor(str(self.predictor_path))
        except RuntimeError as exc:  # dlib 读取损坏/不兼容的 .dat 时抛 RuntimeError
            raise RuntimeError(
                f"dlib 关键点模型无法加载（文件可能已损坏）：{self.predictor_path}。"
                f"删除该文件后重新启动即可自动重新下载。原始错误：{exc}"
            ) from exc
        self._yawn_start: Optional[float] = None
        self._lean_start: Optional[float] = None
        # 按侧倾来源（hip / shoulder）分别学习坐姿基线，两者量纲接近但基准不同。
        self._lean_baseline: dict[str, float] = {}
        self._lean_updates: dict[str, int] = {}
        self._lean_updated_at: dict[str, float] = {}
        self._pose: Optional[BodyPoseDetector] = None
        # 上半身肢体动作是“可选增强”：OpenPose 权重约 200 MB，没有可靠的直链，
        # 无法像 dlib 模型那样自动补全。缺失时降级为“打哈欠 + 头部姿态”，
        # 不能让整条识别链路（眨眼 / 情绪 / 专注融合）因为一个可选项而起不来。
        self.pose_available = False
        self.pose_disabled_reason: Optional[str] = None
        if self.config.pose_enabled:
            try:
                self._pose = BodyPoseDetector(
                    model_path=self.config.pose_model_path,
                    interval=self.config.pose_interval,
                    device=self.config.pose_device,
                )
                self.pose_available = True
            except (FileNotFoundError, RuntimeError, OSError) as exc:
                self.pose_disabled_reason = str(exc)
                print(
                    f"[warn] 上半身肢体动作检测已停用，仅使用打哈欠与头部姿态：{exc}"
                )

    def process_frame(self, frame) -> FatigueResult:
        """输入一帧 BGR 图像，返回 :class:`FatigueResult`。"""
        # OpenPose 上半身肢体动作（启用时按隔帧策略运行，且不依赖人脸检测）。
        body_pose = self._pose.process_frame(frame) if self._pose is not None else None

        # 肢体动作疲劳：先按来源学习“正常坐姿”基线，再判断相对基线的偏移。
        # 这样坐姿后仰、摄像头安装角度不会直接顶到阈值，也能兼容髋部不可见时
        # 用肩线倾角降级出来的侧倾量。
        now = time.monotonic()
        lean_angle = (
            body_pose.lean_angle
            if body_pose is not None and body_pose.person_detected else None
        )
        lean_source = body_pose.lean_source if body_pose is not None else None

        deviation = None
        if lean_angle is not None and lean_source is not None:
            self._update_lean_baseline(lean_source, lean_angle, now)
            baseline = self._lean_baseline.get(lean_source)
            if baseline is not None:
                deviation = abs(lean_angle - baseline)

        if deviation is not None and self._lean_exceeded(deviation):
            if self._lean_start is None:
                self._lean_start = now
            pose_lean_duration = now - self._lean_start
        else:
            self._lean_start = None
            pose_lean_duration = 0.0
        pose_drowsy = pose_lean_duration >= self.config.pose_fatigue_seconds

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray, 1)

        if not faces:
            self._yawn_start = None
            return FatigueResult(
                face_detected=False,
                mar=None,
                pitch=None,
                yaw=None,
                roll=None,
                is_yawning=False,
                yawn_duration=0.0,
                is_drowsy=pose_drowsy,
                pose_drowsy=pose_drowsy,
                pose_lean_duration=pose_lean_duration,
                pose=body_pose,
            )

        # 取面积最大的人脸，与 monitoring 中情绪识别保持一致。
        rect = max(faces, key=lambda r: r.width() * r.height())
        # dlib 框可能越界，裁剪到图像内，供上层直接切片做情绪 ROI。
        height, width = frame.shape[:2]
        x = max(0, min(int(rect.left()), width - 1))
        y = max(0, min(int(rect.top()), height - 1))
        w = max(1, min(int(rect.width()), width - x))
        h = max(1, min(int(rect.height()), height - y))
        face_box = [x, y, w, h]
        shape = self.predictor(gray, rect)
        landmarks = [(p.x, p.y) for p in shape.parts()]

        mar = mouth_aspect_ratio(landmarks)
        pitch = yaw = roll = None
        pose = head_pose(landmarks, frame.shape)
        if pose is not None and len(pose) >= 3:
            pitch, yaw, roll = float(pose[0]), float(pose[1]), float(pose[2])

        if mar > self.config.mar_threshold:
            if self._yawn_start is None:
                self._yawn_start = now
            is_yawning = True
            yawn_duration = now - self._yawn_start
        else:
            self._yawn_start = None
            is_yawning = False
            yawn_duration = 0.0

        # 最终疲劳判定：打哈欠疲劳 或 肢体动作疲劳，任一即视为疲劳。
        is_drowsy = (
            (is_yawning and yawn_duration >= self.config.yawn_seconds)
            or pose_drowsy
        )

        return FatigueResult(
            face_detected=True,
            mar=mar,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            is_yawning=is_yawning,
            yawn_duration=yawn_duration,
            is_drowsy=is_drowsy,
            pose_drowsy=pose_drowsy,
            pose_lean_duration=pose_lean_duration,
            pose=body_pose,
            face_box=face_box,
        )

    def _update_lean_baseline(self, source: str, angle: float, now: float) -> None:
        """按来源学习正常坐姿基线，只在前 N 个“看起来正常”的样本上更新。"""
        baseline = self._lean_baseline.get(source)
        if baseline is None:
            self._lean_baseline[source] = angle
            self._lean_updates[source] = 0
            self._lean_updated_at[source] = now
            return
        if self._lean_updates.get(source, 0) >= self.config.pose_baseline_updates:
            return
        # 姿态结果按隔帧复用，限制更新频率，避免同一帧结果被重复计入。
        if now - self._lean_updated_at.get(source, 0.0) < 1.0:
            return
        # 已经明显偏离的样本不进入基线，否则会把真疲劳学成“正常坐姿”。
        if abs(angle - baseline) > self.config.pose_lean_threshold * 0.5:
            return
        alpha = self.config.pose_baseline_alpha
        self._lean_baseline[source] = baseline + alpha * (angle - baseline)
        self._lean_updates[source] = self._lean_updates.get(source, 0) + 1
        self._lean_updated_at[source] = now

    def _lean_exceeded(self, deviation: float) -> bool:
        """带迟滞的阈值判断：进入用全阈值，退出用按比例下调的阈值。"""
        enter = self.config.pose_lean_threshold
        if self._lean_start is not None:
            return deviation > enter * self.config.pose_lean_exit_ratio
        return deviation > enter

    def reset(self) -> None:
        """重置打哈欠计时、侧倾计时、坐姿基线与肢体动作缓存。"""
        self._yawn_start = None
        self._lean_start = None
        self._lean_baseline.clear()
        self._lean_updates.clear()
        self._lean_updated_at.clear()
        if self._pose is not None:
            self._pose.reset()

    def close(self) -> None:
        """释放模型资源。"""
        self._yawn_start = None
        self._lean_start = None
        if self._pose is not None:
            self._pose.close()
        self._pose = None