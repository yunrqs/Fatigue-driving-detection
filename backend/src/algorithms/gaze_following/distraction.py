"""Sliding-window cognitive distraction assessment from gaze and head pose."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

COGNITIVE_DISTRACTION_THRESHOLD = 60.0


@dataclass(frozen=True)
class _GazeSample:
    timestamp: float
    x: float
    y: float
    outside: bool


class DistractionAssessor:
    """Produces an explainable 0-100 distraction score over a five-second window."""

    WINDOW_SECONDS = 5.0
    MAX_SAMPLE_GAP_SECONDS = 1.0
    DISTRACTED_SECONDS = 3.0
    CENTER_X = (0.2, 0.8)
    CENTER_Y = (0.15, 0.85)
    FIXATION_MIN_SECONDS = 1.5
    FIXATION_MAX_SPREAD = 0.02

    def __init__(self) -> None:
        self._samples: deque[_GazeSample] = deque()
        self._outside_since: Optional[float] = None

    def reset(self) -> None:
        self._samples.clear()
        self._outside_since = None

    def update(
        self,
        timestamp: float,
        gaze: dict,
        pitch: Optional[float],
        yaw: Optional[float],
        attention: Optional[dict],
        enabled: bool = True,
    ) -> dict:
        if not enabled:
            self.reset()
            return self._unavailable()

        x = gaze.get("normalized_x")
        y = gaze.get("normalized_y")
        if (
            not gaze.get("calibrated")
            or gaze.get("status") != "tracking"
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
        ):
            self._outside_since = None
            return self._unavailable()

        x, y = float(x), float(y)
        if (
            self._samples
            and timestamp - self._samples[-1].timestamp > self.MAX_SAMPLE_GAP_SECONDS
        ):
            self._outside_since = None
        outside = not (
            self.CENTER_X[0] <= x <= self.CENTER_X[1]
            and self.CENTER_Y[0] <= y <= self.CENTER_Y[1]
        )
        self._samples.append(_GazeSample(timestamp, x, y, outside))
        while self._samples and timestamp - self._samples[0].timestamp > self.WINDOW_SECONDS:
            self._samples.popleft()

        if outside:
            if self._outside_since is None:
                self._outside_since = timestamp
            outside_duration = max(0.0, timestamp - self._outside_since)
        else:
            self._outside_since = None
            outside_duration = 0.0

        outside_ratio = sum(sample.outside for sample in self._samples) / len(self._samples)
        recent = [
            sample for sample in self._samples
            if timestamp - sample.timestamp <= self.FIXATION_MIN_SECONDS
        ]
        fixation = self._is_peripheral_fixation(recent, timestamp)

        head_pose_score = max(
            self._angle_score(yaw, warning=20.0, maximum=50.0),
            self._angle_score(pitch, warning=18.0, maximum=40.0),
        )
        attention_score = self._attention_score(attention)
        duration_score = min(1.0, outside_duration / self.DISTRACTED_SECONDS)
        probability = (
            0.40 * outside_ratio
            + 0.25 * duration_score
            + 0.15 * float(fixation)
            + 0.15 * head_pose_score
            + 0.05 * attention_score
        )
        probability_percent = round(max(0.0, min(100.0, probability * 100.0)), 1)

        return {
            "available": True,
            "probability": probability_percent,
            "distracted": probability_percent > COGNITIVE_DISTRACTION_THRESHOLD,
            "gaze_outside": outside,
            "gaze_deviation_seconds": round(outside_duration, 2),
            "gaze_outside_ratio": round(outside_ratio, 3),
            "fixation_stagnation": fixation,
            "head_pose_score": round(head_pose_score, 3),
            "attention_state": (attention or {}).get("state", "unknown"),
        }

    @staticmethod
    def _is_peripheral_fixation(samples: list[_GazeSample], now: float) -> bool:
        if (
            len(samples) < 4
            or samples[-1].timestamp - samples[0].timestamp
            < DistractionAssessor.FIXATION_MIN_SECONDS
        ):
            return False
        if not all(sample.outside for sample in samples) or not samples[-1].outside:
            return False
        mean_x = sum(sample.x for sample in samples) / len(samples)
        mean_y = sum(sample.y for sample in samples) / len(samples)
        spread_x = max(abs(sample.x - mean_x) for sample in samples)
        spread_y = max(abs(sample.y - mean_y) for sample in samples)
        return (
            now - samples[0].timestamp >= DistractionAssessor.FIXATION_MIN_SECONDS
            and max(spread_x, spread_y) <= DistractionAssessor.FIXATION_MAX_SPREAD
        )

    @staticmethod
    def _angle_score(value: Optional[float], warning: float, maximum: float) -> float:
        if value is None:
            return 0.0
        return max(0.0, min(1.0, (abs(value) - warning) / (maximum - warning)))

    @staticmethod
    def _attention_score(attention: Optional[dict]) -> float:
        if not attention:
            return 0.0
        confidence = max(0.0, min(1.0, float(attention.get("confidence", 0.0))))
        state = attention.get("state")
        if state == "spontaneous_mw":
            return confidence
        if state == "deliberate_mw":
            return confidence * 0.8
        return 0.0

    @staticmethod
    def _unavailable() -> dict:
        return {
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
