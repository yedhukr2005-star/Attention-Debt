"""Break recommendations driven by the smoothed Cognitive Drift Score.

The advisor is deliberately conservative:

* the score must stay above the threshold for ``sustain_s`` seconds;
* a tier-1 alert asks for a 10-minute break, tier 2 (threshold + offset)
  asks for 20 minutes;
* once acknowledged, the same tier is not repeated for ``cooldown_s``,
  but an *escalation* to a higher tier may still alert immediately;
* the card clears only when the score falls ``hysteresis`` below the
  threshold, so it does not flicker around the boundary.
"""
from __future__ import annotations

from dataclasses import dataclass

from utils.config import (
    BREAK_COOLDOWN_S,
    BREAK_HYSTERESIS,
    BREAK_SCORE_THRESHOLD,
    BREAK_SECOND_TIER_OFFSET,
    BREAK_SUSTAIN_S,
    BREAK_TIERS,
)


@dataclass
class Recommendation:
    level: int
    rest_minutes: int
    title: str
    message: str
    score: float
    t_s: float


class BreakAdvisor:
    def __init__(
        self,
        sustain_s: float = BREAK_SUSTAIN_S,
        cooldown_s: float = BREAK_COOLDOWN_S,
        hysteresis: float = BREAK_HYSTERESIS,
        second_tier_offset: float = BREAK_SECOND_TIER_OFFSET,
    ) -> None:
        self.sustain_s = sustain_s
        self.cooldown_s = cooldown_s
        self.hysteresis = hysteresis
        self.second_tier_offset = second_tier_offset
        self.active: Recommendation | None = None
        self._above_since: float | None = None
        self._cooldown_until = 0.0
        self._alerted_level = 0

    def tier_for(self, score: float, threshold: float) -> int:
        if score >= threshold + self.second_tier_offset:
            return 2
        if score >= threshold:
            return 1
        return 0

    def update(
        self, score: float, t_s: float, threshold: float = BREAK_SCORE_THRESHOLD
    ) -> Recommendation | None:
        # Recovery: clear everything so a future episode can alert again.
        if score < threshold - self.hysteresis:
            self.active = None
            self._above_since = None
            self._alerted_level = 0
            return None
        # Inside the hysteresis band: keep the current card, don't trigger.
        if score < threshold:
            return self.active
        if self._above_since is None:
            self._above_since = t_s
        if t_s - self._above_since < self.sustain_s:
            return self.active

        level = self.tier_for(score, threshold)
        if self.active is not None and self.active.level >= level:
            return self.active  # already showing this tier (or higher)
        if t_s < self._cooldown_until and level <= self._alerted_level:
            return self.active  # cooling down; no repeat of the same tier

        tier = BREAK_TIERS[level]
        self.active = Recommendation(
            level=level,
            rest_minutes=tier["rest_minutes"],
            title=tier["title"],
            message=tier["message"],
            score=score,
            t_s=t_s,
        )
        self._alerted_level = max(self._alerted_level, level)
        return self.active

    def acknowledge(self, t_s: float) -> None:
        """User took the break: hide the card and start the cooldown."""
        self._cooldown_until = t_s + self.cooldown_s
        self.active = None
        self._above_since = None
