"""Observable facial indicators: mouth aspect ratio (yawn candidate).

A yawning mouth is tall and narrow; the ratio is normalised by mouth width
so it does not depend on distance from the camera. It is a rough indicator
only - talking and laughing can also raise it, which is why the baseline
comparison (not an absolute threshold) decides its weight.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from utils.config import MAR_YAWN_THRESHOLD, MOUTH, YAWN_MIN_MS


def mouth_aspect_ratio(points: np.ndarray) -> float:
    upper = points[MOUTH["upper"], :2]
    lower = points[MOUTH["lower"], :2]
    left = points[MOUTH["left"], :2]
    right = points[MOUTH["right"], :2]
    width = float(np.linalg.norm(left - right))
    if width < 1e-6:
        return 0.0
    return float(np.linalg.norm(upper - lower) / width)


@dataclass
class YawnDetector:
    threshold: float = MAR_YAWN_THRESHOLD
    min_ms: int = YAWN_MIN_MS
    _started_ms: int | None = None
    _counted: bool = False

    def update(self, timestamp_ms: int, mar: float, face: bool) -> int:
        """Return 1 when a sustained yawn candidate completes, else 0."""
        if not face or mar < self.threshold:
            counted = 1 if (self._started_ms is not None and self._counted) else 0
            self._started_ms = None
            self._counted = False
            return counted
        if self._started_ms is None:
            self._started_ms = timestamp_ms
        elif not self._counted and timestamp_ms - self._started_ms >= self.min_ms:
            self._counted = True
        return 0
