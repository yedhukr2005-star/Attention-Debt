"""Phase 1b tests: EAR, blink state machine, head pose, gaze, mouth ratio."""
from __future__ import annotations

import numpy as np
import pytest

from modules.blink_detection import BlinkDetector
from modules.eye_tracking import analyse_eyes, eye_aspect_ratio
from modules.facial_indicators import YawnDetector, mouth_aspect_ratio
from modules.gaze_tracking import GazeTracker
from modules.head_pose import estimate_head_pose
from modules.metrics import PerceptionPipeline
from utils.config import LEFT_EYE_EAR, MOUTH, RIGHT_EYE_EAR


def _open_eye_points() -> np.ndarray:
    """Landmarks where both eyes are wide open (EAR well above threshold)."""
    pts = np.tile(np.array([[0.5, 0.5, 0.0]]), (478, 1))
    # Right eye: p1..p6 with a tall vertical opening.
    coords = {
        33: (0.40, 0.50), 160: (0.42, 0.47), 158: (0.45, 0.47),
        133: (0.47, 0.50), 153: (0.45, 0.53), 144: (0.42, 0.53),
        263: (0.53, 0.50), 385: (0.55, 0.47), 387: (0.58, 0.47),
        362: (0.60, 0.50), 380: (0.58, 0.53), 373: (0.55, 0.53),
        468: (0.435, 0.50), 473: (0.565, 0.50),
    }
    for idx, (x, y) in coords.items():
        pts[idx, :2] = (x, y)
    return pts


def test_ear_open_eye_is_high_and_closed_is_low():
    pts = _open_eye_points()
    ear_open = eye_aspect_ratio(pts, RIGHT_EYE_EAR)
    assert ear_open > 0.3

    closed = pts.copy()
    # Collapse each upper lid onto its matching lower lid point so the
    # vertical distance in the EAR formula becomes zero.
    for upper, lower in ((160, 144), (158, 153), (385, 380), (387, 373)):
        closed[upper, :2] = closed[lower, :2]
    assert eye_aspect_ratio(closed, RIGHT_EYE_EAR) < 0.05
    assert eye_aspect_ratio(closed, LEFT_EYE_EAR) < 0.05


def test_analyse_eyes_reports_closure_and_gaze():
    open_obs = analyse_eyes(_open_eye_points())
    assert not open_obs.closed
    assert -1 <= open_obs.gaze_x <= 1

    closed = _open_eye_points()
    for upper, lower in ((160, 144), (158, 153), (385, 380), (387, 373)):
        closed[upper, :2] = closed[lower, :2]
    assert analyse_eyes(closed).closed


def test_blink_state_machine_counts_a_blink():
    det = BlinkDetector(min_blink_ms=50, prolonged_ms=500)
    det.update(0, closed=False)
    det.update(100, closed=True)
    stats = det.update(250, closed=False)  # 150 ms blink
    assert stats.blink_count == 1
    assert stats.last_blink_duration_ms == 150


def test_short_flicker_and_prolonged_closure_are_not_blinks():
    det = BlinkDetector(min_blink_ms=60, prolonged_ms=500)
    det.update(0, closed=True)
    det.update(20, closed=False)     # too short -> ignored
    det.update(100, closed=True)
    stats = det.update(900, closed=False)  # 800 ms -> prolonged
    assert stats.blink_count == 0
    assert stats.prolonged_count == 1


def test_perclos_tracks_closed_fraction():
    det = BlinkDetector()
    for t in range(0, 1000, 100):
        det.update(t, closed=t < 500)
    stats = det.update(1000, closed=False)
    assert 0.4 <= stats.perclos <= 0.6


def test_head_pose_forward_face_is_near_zero():
    pts = np.tile(np.array([[0.5, 0.5, 0.0]]), (478, 1))
    # Front-facing layout: nose centre, chin below, eyes above, mouth lower.
    pts[1, :2] = (0.50, 0.52)
    pts[152, :2] = (0.50, 0.80)
    pts[33, :2] = (0.38, 0.42)
    pts[263, :2] = (0.62, 0.42)
    pts[61, :2] = (0.43, 0.65)
    pts[291, :2] = (0.57, 0.65)
    pose = estimate_head_pose(pts, 640, 480)
    assert pose.ok
    assert abs(pose.yaw) < 20 and abs(pose.pitch) < 20


def test_gaze_tracker_dispersion_grows_with_movement():
    tracker = GazeTracker(window=20)
    for _ in range(10):
        steady = tracker.update(0.0, 0.0)
    assert steady.dispersion < 0.01
    for value in (-0.5, 0.5) * 5:
        moving = tracker.update(value, 0.0)
    assert moving.dispersion > steady.dispersion


def test_mouth_aspect_ratio_and_yawn_detector():
    pts = _open_eye_points()
    pts[MOUTH["upper"], :2] = (0.50, 0.60)
    pts[MOUTH["lower"], :2] = (0.50, 0.66)
    pts[MOUTH["left"], :2] = (0.45, 0.63)
    pts[MOUTH["right"], :2] = (0.55, 0.63)
    mar = mouth_aspect_ratio(pts)
    assert mar == pytest.approx(0.06 / 0.10, rel=1e-3)

    yawn = YawnDetector(threshold=0.4, min_ms=500)
    assert yawn.update(0, 0.6, face=True) == 0
    yawn.update(600, 0.6, face=True)
    assert yawn.update(700, 0.2, face=True) == 1   # completes once
    assert yawn.update(800, 0.2, face=True) == 0   # not twice


def test_pipeline_aggregates_window_features():
    pipe = PerceptionPipeline(window_s=0.0)  # every frame closes a window
    pts = _open_eye_points()
    for t in range(0, 500, 50):
        pipe.process(pts, 640, 480, t)
        pipe.maybe_close_window()
    assert pipe.history
    window = pipe.history[-1]
    assert window.face_ratio == pytest.approx(1.0)
    assert set(window.as_dict()) >= {"perclos", "gaze_dispersion", "head_motion"}


def test_pipeline_handles_missing_face():
    pipe = PerceptionPipeline(window_s=0.0)
    metrics = pipe.process(None, 640, 480, 0)
    assert not metrics.face
    window = pipe.maybe_close_window()
    assert window is not None and window.face_ratio == 0.0
