"""Head pose (yaw / pitch / roll) from landmarks via solvePnP.

A generic 3D face model is matched to six 2D landmarks, then the rotation
vector is decomposed into Euler angles in degrees.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from utils.config import HEAD_POSE_LANDMARKS, HEAD_POSE_MODEL_POINTS


@dataclass
class HeadPose:
    yaw: float = 0.0      # + right, - left
    pitch: float = 0.0    # + down, - up
    roll: float = 0.0
    ok: bool = False


def estimate_head_pose(landmarks: np.ndarray, width: int, height: int) -> HeadPose:
    """Estimate head pose from normalised landmarks (x, y in 0..1)."""
    image_points = np.array(
        [[landmarks[i, 0] * width, landmarks[i, 1] * height]
         for i in HEAD_POSE_LANDMARKS],
        dtype=np.float64,
    )
    model_points = np.array(HEAD_POSE_MODEL_POINTS, dtype=np.float64)
    focal = float(width)
    centre = (width / 2.0, height / 2.0)
    camera_matrix = np.array(
        [[focal, 0, centre[0]], [0, focal, centre[1]], [0, 0, 1]], dtype=np.float64
    )
    dist = np.zeros((4, 1))
    ok, rvec, _tvec = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return HeadPose(ok=False)

    rot, _ = cv2.Rodrigues(rvec)
    # Decompose R = Rz(roll) Ry(yaw) Rx(pitch) in the camera frame
    # (x right, y down, z forward). Magnitudes are what matter for the
    # "turned away" check; signs follow the camera convention.
    sy = math.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
    pitch = math.degrees(math.atan2(-rot[2, 0], sy))
    yaw = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
    roll = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
    return HeadPose(yaw=yaw, pitch=pitch, roll=roll, ok=True)
