"""Drawing helpers for the live webcam overlay."""
from __future__ import annotations

import cv2
import numpy as np

from utils.config import (
    FACE_OVAL,
    LEFT_EYE_CONTOUR,
    RIGHT_EYE_CONTOUR,
    STATUS_COLORS,
)


def _px(landmarks: np.ndarray, index: int, width: int, height: int) -> tuple[int, int]:
    return int(landmarks[index, 0] * width), int(landmarks[index, 1] * height)


def draw_face_overlay(frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Draw the face oval and both eye contours on a BGR frame (in place)."""
    height, width = frame.shape[:2]
    color = (255, 196, 92)  # BGR accent

    for contour in (FACE_OVAL, RIGHT_EYE_CONTOUR, LEFT_EYE_CONTOUR):
        points = np.array(
            [_px(landmarks, idx, width, height) for idx in contour], dtype=np.int32
        )
        cv2.polylines(frame, [points], isClosed=False, color=color, thickness=1)

    # Iris centres, if present.
    for idx in (468, 473):
        if idx < len(landmarks):
            centre = _px(landmarks, idx, width, height)
            cv2.circle(frame, centre, 3, (0, 229, 255), -1)
    return frame


def draw_status_badge(frame: np.ndarray, text: str, status: str = "steady") -> np.ndarray:
    """Draw a small status pill in the top-left corner of the frame."""
    height, width = frame.shape[:2]
    color = STATUS_COLORS.get(status, "#64748B")
    bgr = tuple(int(color[i : i + 2], 16) for i in (5, 3, 1))  # hex -> BGR

    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (12, 12), (28 + text_w, 44 + text_h // 2), bgr, -1)
    cv2.putText(
        frame,
        text,
        (20, 34 + text_h // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (17, 15, 11),
        1,
        cv2.LINE_AA,
    )
    return frame


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Could not encode frame as JPEG")
    return buffer.tobytes()
