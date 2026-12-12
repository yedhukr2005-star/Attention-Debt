"""Eye geometry: Eye Aspect Ratio (EAR), closure and iris-based gaze.

All measurements are ratios, so they do not depend on how far the person
sits from the camera. They are behavioural observations, not clinical
measurements.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from utils.config import (
    EAR_CLOSED_THRESHOLD,
    IRIS_LEFT,
    IRIS_RIGHT,
    LEFT_EYE,
    LEFT_EYE_EAR,
    RIGHT_EYE,
    RIGHT_EYE_EAR,
)


def eye_aspect_ratio(points: np.ndarray, indices: tuple[int, ...]) -> float:
    """Classic EAR: (|p2-p6| + |p3-p5|) / (2 |p1-p4|).

    ``points`` is an (N, >=2) array of coordinates; ``indices`` are six
    landmark indices in the p1..p6 order.
    """
    p1, p2, p3, p4, p5, p6 = (points[i, :2] for i in indices)
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = 2.0 * np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return 0.0
    return float(vertical / horizontal)


def eye_closure(points: np.ndarray, eye: dict, iris_index: int) -> float:
    """Vertical opening of one eye normalised by its iris width (0 = shut)."""
    upper = points[eye["upper"][0], :2]
    lower = points[eye["lower"][0], :2]
    iris = points[iris_index, :2]
    outer = points[eye["outer"], :2]
    inner = points[eye["inner"], :2]
    scale = max(float(np.linalg.norm(outer - inner)), 1e-6)
    return float(np.linalg.norm(upper - lower) / scale)


@dataclass
class EyeObservation:
    ear_left: float
    ear_right: float
    ear: float
    closed: bool
    gaze_x: float      # -1 (left) .. +1 (right), averaged over eyes
    gaze_y: float      # -1 (up) .. +1 (down)


def analyse_eyes(points: np.ndarray, closed_threshold: float = EAR_CLOSED_THRESHOLD) -> EyeObservation:
    """Compute EAR, closure state and iris-relative gaze from landmarks."""
    ear_left = eye_aspect_ratio(points, LEFT_EYE_EAR)
    ear_right = eye_aspect_ratio(points, RIGHT_EYE_EAR)
    ear = (ear_left + ear_right) / 2.0

    # Iris position inside each eye box, mapped to -1..1.
    def iris_offset(eye: dict, iris_index: int) -> tuple[float, float]:
        outer = points[eye["outer"], :2]
        inner = points[eye["inner"], :2]
        upper = points[eye["upper"][0], :2]
        lower = points[eye["lower"][0], :2]
        iris = points[iris_index, :2]
        centre = (outer + inner) / 2.0
        half_w = max(float(np.linalg.norm(inner - outer)) / 2.0, 1e-6)
        half_h = max(abs(float(upper[1] - lower[1])) / 2.0, 1e-6)
        return (
            float(np.clip((iris[0] - centre[0]) / half_w, -1, 1)),
            float(np.clip((iris[1] - (upper[1] + lower[1]) / 2.0) / half_h, -1, 1)),
        )

    gx_r, gy_r = iris_offset(RIGHT_EYE, IRIS_RIGHT)
    gx_l, gy_l = iris_offset(LEFT_EYE, IRIS_LEFT)
    return EyeObservation(
        ear_left=ear_left,
        ear_right=ear_right,
        ear=ear,
        closed=ear < closed_threshold,
        gaze_x=(gx_r + gx_l) / 2.0,
        gaze_y=(gy_r + gy_l) / 2.0,
    )
