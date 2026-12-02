"""Heuristic phone-call gesture detection from upper-body pose landmarks."""

from __future__ import annotations

import math
from typing import Optional

from backend.src.algorithms.bodyrecognition.types import BodyPoseResult


class PhoneCallDetector:
    """Detects a hand-near-ear, bent-elbow gesture sustained for over five seconds."""

    DURATION_SECONDS = 5.0
    POSE_GAP_SECONDS = 1.5

    def __init__(self) -> None:
        self._gesture_started_at: Optional[float] = None
        self._last_gesture_at: Optional[float] = None

    def update(
        self, pose: Optional[BodyPoseResult], timestamp: float
    ) -> tuple[bool, float]:
        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")

        if not _is_phone_call_gesture(pose):
            self.reset()
            return False, 0.0

        if (
            self._gesture_started_at is None
            or self._last_gesture_at is None
            or timestamp - self._last_gesture_at > self.POSE_GAP_SECONDS
        ):
            self._gesture_started_at = timestamp
        self._last_gesture_at = timestamp
        duration = max(0.0, timestamp - self._gesture_started_at)
        return duration > self.DURATION_SECONDS, duration

    def reset(self) -> None:
        self._gesture_started_at = None
        self._last_gesture_at = None


def _is_phone_call_gesture(pose: Optional[BodyPoseResult]) -> bool:
    if pose is None or not pose.person_detected:
        return False
    if pose.left_shoulder is None or pose.right_shoulder is None:
        return False

    shoulder_width = math.dist(pose.left_shoulder, pose.right_shoulder)
    if shoulder_width <= 0:
        return False
    wrist_distance_limit = max(18.0, shoulder_width * 0.4)

    sides = (
        (pose.left_wrist, pose.left_ear or pose.nose, pose.left_elbow_angle),
        (pose.right_wrist, pose.right_ear or pose.nose, pose.right_elbow_angle),
    )
    for wrist, head_point, elbow_angle in sides:
        if wrist is None or head_point is None or elbow_angle is None:
            continue
        if not 35.0 <= elbow_angle <= 150.0:
            continue
        if math.dist(wrist, head_point) <= wrist_distance_limit:
            return True
    return False
