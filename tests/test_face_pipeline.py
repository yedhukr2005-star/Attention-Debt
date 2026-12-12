"""Phase 1 tests: face landmarker wrapper and overlay helpers."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from modules.face_detection import FaceDetector, FaceModelError, FaceResult
from modules.overlay import draw_face_overlay, draw_status_badge, encode_jpeg


def _synthetic_face() -> np.ndarray:
    """A simple drawn face that MediaPipe reliably detects."""
    img = np.full((480, 640, 3), 235, dtype=np.uint8)
    cv2.ellipse(img, (320, 250), (110, 150), 0, 0, 360, (170, 200, 225), -1)
    for cx in (270, 370):
        cv2.ellipse(img, (cx, 220), (28, 12), 0, 0, 360, (245, 245, 245), -1)
        cv2.circle(img, (cx, 220), 8, (40, 40, 40), -1)
        cv2.line(img, (cx - 30, 195), (cx + 30, 190), (60, 60, 60), 4)
    cv2.line(img, (320, 230), (320, 290), (120, 140, 170), 5)
    cv2.ellipse(img, (320, 330), (45, 16), 0, 0, 180, (60, 60, 120), 3)
    return img


def test_detector_finds_synthetic_face_and_returns_478_landmarks():
    with FaceDetector() as detector:
        result = detector.detect(_synthetic_face(), timestamp_ms=0)
    assert isinstance(result, FaceResult)
    assert result.detected
    assert result.landmarks is not None
    assert result.landmarks.shape == (478, 3)
    assert np.all((result.landmarks[:, :2] >= 0) & (result.landmarks[:, :2] <= 1))


def test_video_timestamps_are_strictly_increasing():
    with FaceDetector() as detector:
        first = detector.detect(_synthetic_face(), timestamp_ms=10)
        second = detector.detect(_synthetic_face(), timestamp_ms=10)  # repeated
    assert second.timestamp_ms > first.timestamp_ms


def test_blank_image_has_no_face():
    with FaceDetector() as detector:
        result = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8), timestamp_ms=0)
    assert not result.detected
    assert result.landmarks is None


def test_missing_model_raises_clear_error(tmp_path):
    with pytest.raises(FaceModelError, match="Face model not found"):
        FaceDetector(model_path=tmp_path / "missing.task")


def test_overlay_draws_without_mutating_shape():
    with FaceDetector() as detector:
        result = detector.detect(_synthetic_face(), timestamp_ms=0)
    frame = _synthetic_face()
    before = frame.copy()
    out = draw_face_overlay(frame, result.landmarks)
    assert out.shape == before.shape
    assert not np.array_equal(out, before)  # something was drawn


def test_status_badge_and_jpeg_encoding():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_status_badge(frame, "Face detected", "steady")
    assert frame.sum() > 0
    jpeg = encode_jpeg(frame)
    assert jpeg[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (480, 640, 3)
