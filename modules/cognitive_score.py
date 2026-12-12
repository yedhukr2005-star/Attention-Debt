"""Personal Cognitive Drift Score.

For each behavioural feature i with current value x_i and baseline
median m_i and scaled MAD s_i:

    z_i   = (x_i - m_i) / s_i                 robust deviation
    d_i   = min(|z_i| / Z_SATURATION, 1)      saturated magnitude, 0..1
    g     = 0.5 + 0.5 * min(k / K, 1)         multi-indicator gate
    raw   = 100 * g * sum(w_i d_i) / sum(w_i)
    S_t   = a * raw + (1 - a) * S_prev,   a = 1 - exp(-dt / TAU)

k is the number of indicators with d_i >= DEVIATION_THRESHOLD and K is the
number required for a full gate (3). |z| is used on purpose: more blinking
or more head movement is not automatically worse, only *different* from
this person's normal - so one noisy feature cannot raise the score alone.

Status bands map the smoothed score to non-medical labels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from modules.baseline import Baseline
from utils.config import (
    DEVIATION_THRESHOLD,
    SMOOTHING_TAU_S,
    STATUS_BANDS,
    Z_SATURATION,
)


@dataclass
class FeatureContribution:
    name: str
    value: float
    baseline: float
    z: float
    magnitude: float      # d_i, 0..1
    weight: float
    direction: str        # "above" / "below" / "normal"


@dataclass
class DriftResult:
    score: float = 0.0
    raw_score: float = 0.0
    status: str = "calibrating"
    gate: float = 0.0
    indicators: int = 0
    contributions: list[FeatureContribution] = field(default_factory=list)

    def explanation(self) -> str:
        elevated = [c for c in self.contributions if c.magnitude >= DEVIATION_THRESHOLD]
        elevated.sort(key=lambda c: c.weight * c.magnitude, reverse=True)
        if not elevated:
            return "All indicators are close to your personal baseline."
        parts = [
            f"{c.name.replace('_', ' ')} {c.direction} baseline ({c.z:+.1f}σ)"
            for c in elevated[:3]
        ]
        return "Largest deviations: " + ", ".join(parts) + "."


def status_for_score(score: float) -> str:
    for upper, key in STATUS_BANDS:
        if score < upper:
            return key
    return STATUS_BANDS[-1][1]


class CognitiveDriftScore:
    """Stateful scorer: feed one window at a time, keep the smoothed score."""

    def __init__(self, full_gate_indicators: int = 3, tau_s: float = SMOOTHING_TAU_S) -> None:
        self.full_gate_indicators = max(full_gate_indicators, 1)
        self.tau_s = tau_s
        self.score = 0.0
        self._last_t: float | None = None
        self.last: DriftResult = DriftResult()

    def reset(self) -> None:
        self.score = 0.0
        self._last_t = None
        self.last = DriftResult()

    def update(self, features: dict[str, float], baseline: Baseline, t_s: float) -> DriftResult:
        total_w = 0.0
        weighted = 0.0
        indicators = 0
        contributions: list[FeatureContribution] = []
        for name, weight in baseline.weights.items():
            if name not in features or name not in baseline.center:
                continue
            value = float(features[name])
            centre = baseline.center[name]
            spread = max(baseline.spread[name], 1e-6)
            z = (value - centre) / spread
            magnitude = min(abs(z) / Z_SATURATION, 1.0)
            if magnitude >= DEVIATION_THRESHOLD:
                indicators += 1
            weighted += weight * magnitude
            total_w += weight
            contributions.append(
                FeatureContribution(
                    name=name,
                    value=value,
                    baseline=centre,
                    z=z,
                    magnitude=magnitude,
                    weight=weight,
                    direction="above" if z > 0 else ("below" if z < 0 else "normal"),
                )
            )

        weighted_mean = weighted / total_w if total_w else 0.0
        gate = 0.5 + 0.5 * min(indicators / self.full_gate_indicators, 1.0)
        raw = 100.0 * gate * weighted_mean

        dt = 0.0 if self._last_t is None else max(t_s - self._last_t, 0.0)
        self._last_t = t_s
        alpha = 1.0 - math.exp(-dt / self.tau_s) if dt > 0 else 0.0
        self.score = alpha * raw + (1.0 - alpha) * self.score

        self.last = DriftResult(
            score=round(self.score, 1),
            raw_score=round(raw, 1),
            status=status_for_score(self.score),
            gate=round(gate, 2),
            indicators=indicators,
            contributions=contributions,
        )
        return self.last
