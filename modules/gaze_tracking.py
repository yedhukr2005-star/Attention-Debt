"""Gaze dispersion and head-movement summaries over a rolling window.

Dispersion (standard deviation of gaze ratios) measures how much the eyes
scan around; head motion measures how much the head moves. Neither is
"bad" on its own - both are compared with the personal baseline later.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class GazeSummary:
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    dispersion: float = 0.0     # std of gaze position over the window


class GazeTracker:
    def __init__(self, window: int = 150) -> None:
        self._xs: deque = deque(maxlen=window)
        self._ys: deque = deque(maxlen=window)

    def update(self, gaze_x: float, gaze_y: float) -> GazeSummary:
        self._xs.append(gaze_x)
        self._ys.append(gaze_y)
        if len(self._xs) < 2:
            return GazeSummary(gaze_x, gaze_y, 0.0)
        spread = float(np.std(self._xs) + np.std(self._ys))
        return GazeSummary(gaze_x, gaze_y, spread)


@dataclass
class HeadMotionSummary:
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    motion: float = 0.0        # mean absolute angular change per frame
    away: bool = False


class HeadMotionTracker:
    def __init__(self, window: int = 150) -> None:
        self._yaw: deque = deque(maxlen=window)
        self._pitch: deque = deque(maxlen=window)

    def update(self, yaw: float, pitch: float, roll: float, yaw_limit: float, pitch_limit: float) -> HeadMotionSummary:
        motion = 0.0
        if self._yaw:
            motion = abs(yaw - self._yaw[-1]) + abs(pitch - self._pitch[-1])
        self._yaw.append(yaw)
        self._pitch.append(pitch)
        if len(self._yaw) > 1:
            motion = (motion + float(np.mean(np.abs(np.diff(self._yaw))))
                      + float(np.mean(np.abs(np.diff(self._pitch))))) / 2.0
        return HeadMotionSummary(
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            motion=motion,
            away=abs(yaw) > yaw_limit or abs(pitch) > pitch_limit,
        )
