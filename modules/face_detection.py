"""MediaPipe Face Landmarker wrapper using the Tasks API.

Uses ``mediapipe.tasks.python.vision.FaceLandmarker`` (the current API),
not the deprecated ``mp.solutions.face_mesh``. VIDEO mode is used for the
live feed and IMAGE mode for single photos.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from utils.config import (
    FACE_DETECTION_CONFIDENCE,
    FACE_MODEL_PATH,
    FACE_PRESENCE_CONFIDENCE,
    FACE_TRACKING_CONFIDENCE,
    MAX_FACES,
)


class FaceModelError(RuntimeError):
    """Raised when the Face Landmarker model is missing or cannot load."""


@dataclass
class FaceResult:
    """One face observation from the landmarker."""

    detected: bool
    landmarks: np.ndarray | None = None   # (478, 3) normalised x, y, z
    timestamp_ms: int = 0

    def point(self, index: int) -> np.ndarray:
        """Normalised (x, y) of one landmark; requires ``detected``."""
        if self.landmarks is None:
            raise ValueError("No landmarks available")
        return self.landmarks[index, :2]


class FaceDetector:
    """Stateful wrapper around MediaPipe's FaceLandmarker."""

    def __init__(
        self,
        model_path: Path | str = FACE_MODEL_PATH,
        running_mode: vision.RunningMode = vision.RunningMode.VIDEO,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FaceModelError(
                f"Face model not found at {model_path}. Download it with:\n"
                "curl -L -o models/face_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/1/face_landmarker.task"
            )
        self.running_mode = running_mode
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_faces=MAX_FACES,
            min_face_detection_confidence=FACE_DETECTION_CONFIDENCE,
            min_face_presence_confidence=FACE_PRESENCE_CONFIDENCE,
            min_tracking_confidence=FACE_TRACKING_CONFIDENCE,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = 0

    def detect(self, rgb: np.ndarray, timestamp_ms: int | None = None) -> FaceResult:
        """Detect one face in an RGB uint8 image.

        In VIDEO mode timestamps must increase strictly, so they are
        clamped internally.
        """
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.running_mode == vision.RunningMode.IMAGE:
            result = self._landmarker.detect(image)
            ts = 0
        else:
            if timestamp_ms is None:
                timestamp_ms = int(time.monotonic() * 1000)
            ts = max(int(timestamp_ms), self._last_ts + 1)
            self._last_ts = ts
            result = self._landmarker.detect_for_video(image, ts)

        if not result.face_landmarks:
            return FaceResult(detected=False, timestamp_ms=ts)
        landmarks = np.array(
            [[lm.x, lm.y, lm.z] for lm in result.face_landmarks[0]], dtype=float
        )
        return FaceResult(detected=True, landmarks=landmarks, timestamp_ms=ts)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
