"""Per-frame perception -> window features.

``PerceptionPipeline`` turns one FaceResult into per-frame measurements
(EAR, blink state, gaze, head pose, mouth ratio) and aggregates them into
window-level features once per second. Those window features are what the
personal baseline and the Cognitive Drift Score consume.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from modules.blink_detection import BlinkDetector, BlinkStats
from modules.eye_tracking import EyeObservation, analyse_eyes
from modules.facial_indicators import YawnDetector, mouth_aspect_ratio
from modules.gaze_tracking import GazeTracker, HeadMotionTracker
from modules.head_pose import HeadPose, estimate_head_pose
from utils.config import HEAD_PITCH_LIMIT_DEG, HEAD_YAW_LIMIT_DEG


@dataclass
class FrameMetrics:
    face: bool = False
    ear: float = 0.0
    eyes_closed: bool = False
    blink_rate_per_min: float = 0.0
    blink_duration_ms: float = 0.0
    perclos: float = 0.0
    prolonged_closures: int = 0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    gaze_dispersion: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    head_motion: float = 0.0
    head_away: bool = False
    mar: float = 0.0
    yawns: int = 0


@dataclass
class WindowFeatures:
    """One row per second: aggregated behavioural features."""

    t_s: float
    face_ratio: float
    blink_rate_per_min: float
    mean_blink_ms: float
    perclos: float
    prolonged_closures: int
    gaze_dispersion: float
    head_motion: float
    head_away_ratio: float
    mar_mean: float
    yawns: int
    ear_mean: float

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.__dict__.items() if k != "t_s"}


class PerceptionPipeline:
    """Stateful per-session perception aggregator (single thread)."""

    def __init__(self, window_s: float = 1.0) -> None:
        self.blink = BlinkDetector()
        self.gaze = GazeTracker()
        self.head = HeadMotionTracker()
        self.yawn = YawnDetector()
        self.yawn_count = 0
        self.started = time.monotonic()
        self._frames: list[FrameMetrics] = []
        self._window_frames: list[FrameMetrics] = []
        self._last_window_t = self.started
        self.window_s = window_s
        self.history: list[WindowFeatures] = []

    def process(
        self, landmarks: np.ndarray | None, width: int, height: int, timestamp_ms: int
    ) -> FrameMetrics:
        if landmarks is None:
            metrics = FrameMetrics(face=False)
            self._frames.append(metrics)
            self._window_frames.append(metrics)
            return metrics

        eyes: EyeObservation = analyse_eyes(landmarks)
        blinks: BlinkStats = self.blink.update(timestamp_ms, eyes.closed)
        pose: HeadPose = estimate_head_pose(landmarks, width, height)
        gaze = self.gaze.update(eyes.gaze_x, eyes.gaze_y)
        head = self.head.update(
            pose.yaw, pose.pitch, pose.roll, HEAD_YAW_LIMIT_DEG, HEAD_PITCH_LIMIT_DEG
        )
        mar = mouth_aspect_ratio(landmarks)
        self.yawn_count += self.yawn.update(timestamp_ms, mar, face=True)

        metrics = FrameMetrics(
            face=True,
            ear=eyes.ear,
            eyes_closed=eyes.closed,
            blink_rate_per_min=blinks.blink_rate_per_min,
            blink_duration_ms=blinks.mean_blink_ms,
            perclos=blinks.perclos,
            prolonged_closures=blinks.prolonged_count,
            gaze_x=gaze.gaze_x,
            gaze_y=gaze.gaze_y,
            gaze_dispersion=gaze.dispersion,
            yaw=pose.yaw,
            pitch=pose.pitch,
            roll=pose.roll,
            head_motion=head.motion,
            head_away=head.away,
            mar=mar,
            yawns=self.yawn_count,
        )
        self._frames.append(metrics)
        self._window_frames.append(metrics)
        return metrics

    def maybe_close_window(self, now: float | None = None) -> WindowFeatures | None:
        """Return aggregated features when a window elapses, else None."""
        now = now if now is not None else time.monotonic()
        if now - self._last_window_t < self.window_s or not self._window_frames:
            return None
        frames = self._window_frames
        faces = [f for f in frames if f.face]
        n = len(frames)
        face_ratio = len(faces) / n if n else 0.0

        def mean(values: list[float]) -> float:
            return float(np.mean(values)) if values else 0.0

        latest = faces[-1] if faces else FrameMetrics()
        perclos = mean([f.perclos for f in faces]) if faces else 0.0
        features = WindowFeatures(
            t_s=now - self.started,
            face_ratio=face_ratio,
            blink_rate_per_min=latest.blink_rate_per_min,
            mean_blink_ms=latest.blink_duration_ms,
            perclos=perclos,
            prolonged_closures=latest.prolonged_closures,
            gaze_dispersion=mean([f.gaze_dispersion for f in faces]),
            head_motion=mean([f.head_motion for f in faces]),
            head_away_ratio=mean([1.0 if f.head_away else 0.0 for f in faces]),
            mar_mean=mean([f.mar for f in faces]),
            yawns=latest.yawns,
            ear_mean=mean([f.ear for f in faces]),
        )
        self.history.append(features)
        self._window_frames = []
        self._last_window_t = now
        return features
