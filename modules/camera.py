"""Webcam access with clear macOS permission errors.

`cv2.VideoCapture` runs inside the Streamlit server process, so macOS
camera permission must be granted to the *terminal app* that launched it
(Terminal, iTerm, VS Code ...), not to the browser.
"""
from __future__ import annotations

import sys

import cv2
import numpy as np

from utils.config import CAMERA_FPS_TARGET, CAMERA_HEIGHT, CAMERA_INDEX, CAMERA_WIDTH

PERMISSION_HINT = (
    "macOS blocks camera access for the app that launched Streamlit. "
    "Open System Settings -> Privacy & Security -> Camera, enable "
    "Terminal / iTerm / VS Code, then restart Streamlit."
)


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or read."""


class Camera:
    """Thin, context-managed wrapper around ``cv2.VideoCapture``."""

    def __init__(
        self,
        index: int = CAMERA_INDEX,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> "Camera":
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"Could not open camera {self.index}. Check that it is connected "
                f"and that the app has camera permission. {PERMISSION_HINT}"
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS_TARGET)
        self._cap = cap
        return self

    def read(self) -> np.ndarray | None:
        """Return the next BGR frame, or ``None`` if the camera stopped."""
        if self._cap is None:
            raise CameraError("Camera is not open. Call open() first.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        return self.open()

    def __exit__(self, *exc_info) -> None:
        self.release()
