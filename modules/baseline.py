"""Personal baseline: calibration window, robust statistics, save/load.

The baseline is this user's *own* normal behaviour, summarised per feature
as a median and a scaled median absolute deviation (MAD). Median/MAD are
used instead of mean/std because a few blinks or a head turn during
calibration should not distort the reference.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from modules.metrics import WindowFeatures
from utils.config import (
    BASELINE_DIR,
    CALIBRATION_MIN_FACE_RATIO,
    CALIBRATION_MIN_WINDOWS,
    CALIBRATION_WARMUP_S,
    SCORE_FEATURE_FLOORS,
)

MAD_TO_SIGMA = 1.4826


@dataclass
class CalibrationQuality:
    ok: bool
    windows: int
    face_ratio: float
    reasons: list[str] = field(default_factory=list)


def _usable(windows: list[WindowFeatures]) -> list[WindowFeatures]:
    """Drop the warm-up seconds and windows with no face at all."""
    if not windows:
        return []
    start = windows[0].t_s
    return [w for w in windows if w.t_s >= start + CALIBRATION_WARMUP_S and w.face_ratio > 0]


def check_calibration_quality(windows: list[WindowFeatures]) -> CalibrationQuality:
    usable = _usable(windows)
    face_ratio = float(np.mean([w.face_ratio for w in usable])) if usable else 0.0
    reasons = []
    if len(usable) < CALIBRATION_MIN_WINDOWS:
        reasons.append(
            f"Need at least {CALIBRATION_MIN_WINDOWS} usable seconds, got {len(usable)}."
        )
    if face_ratio < CALIBRATION_MIN_FACE_RATIO:
        reasons.append(
            f"Face was visible in only {face_ratio:.0%} of calibration frames "
            f"(need {CALIBRATION_MIN_FACE_RATIO:.0%}). Improve lighting and look at the camera."
        )
    return CalibrationQuality(ok=not reasons, windows=len(usable), face_ratio=face_ratio, reasons=reasons)


@dataclass
class Baseline:
    """Per-feature median and scaled MAD, plus metadata."""

    created_at: str
    duration_s: float
    windows: int
    face_ratio: float
    center: dict[str, float] = field(default_factory=dict)
    spread: dict[str, float] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)
    profile: str = "default"

    @property
    def features(self) -> list[str]:
        return list(self.center)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Baseline":
        return cls(**json.loads(text))

    def save(self, directory: Path = BASELINE_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.profile}.json"
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, profile: str = "default", directory: Path = BASELINE_DIR) -> "Baseline | None":
        path = directory / f"{profile}.json"
        if not path.exists():
            return None
        return cls.from_json(path.read_text())


def compute_baseline(
    windows: list[WindowFeatures],
    duration_s: float,
    weights: dict[str, float],
    profile: str = "default",
    created_at: str = "",
) -> Baseline | None:
    """Build a Baseline from calibration windows, or None if quality fails."""
    quality = check_calibration_quality(windows)
    if not quality.ok:
        return None
    usable = _usable(windows)
    rows = [w.as_dict() for w in usable]
    center: dict[str, float] = {}
    spread: dict[str, float] = {}
    for name in rows[0]:
        values = np.array([row[name] for row in rows], dtype=float)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median))) * MAD_TO_SIGMA
        center[name] = median
        spread[name] = max(mad, SCORE_FEATURE_FLOORS.get(name, 1e-3))
    return Baseline(
        created_at=created_at,
        duration_s=duration_s,
        windows=len(usable),
        face_ratio=quality.face_ratio,
        center=center,
        spread=spread,
        weights={k: v for k, v in weights.items() if k in center},
        profile=profile,
    )
