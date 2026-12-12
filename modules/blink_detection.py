"""Blink state machine and PERCLOS.

A blink is a transition closed -> open lasting at least ``MIN_BLINK_MS``.
Closures longer than ``PROLONGED_CLOSURE_MS`` are recorded separately as
prolonged closures (micro-sleep candidates), not as blinks.
PERCLOS is the fraction of time the eyes were closed over a window.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class BlinkStats:
    blink_count: int = 0
    last_blink_ms: int | None = None
    last_blink_duration_ms: float = 0.0
    prolonged_count: int = 0
    perclos: float = 0.0          # 0..1 over the last window
    blink_rate_per_min: float = 0.0
    mean_blink_ms: float = 0.0
    closed: bool = False
    current_closure_ms: float = 0.0


@dataclass
class BlinkDetector:
    closed_threshold: float | None = None
    min_blink_ms: int = 60
    prolonged_ms: int = 500
    perclos_window_ms: int = 60_000
    _closed_since: int | None = None
    _blink_times: deque = field(default_factory=deque)
    _durations: deque = field(default_factory=deque)
    _prolonged: int = 0
    _samples: deque = field(default_factory=deque)  # (ts_ms, closed)

    def update(self, timestamp_ms: int, closed: bool) -> BlinkStats:
        if closed and self._closed_since is None:
            self._closed_since = timestamp_ms
        elif not closed and self._closed_since is not None:
            duration = timestamp_ms - self._closed_since
            if duration >= self.prolonged_ms:
                self._prolonged += 1
            elif duration >= self.min_blink_ms:
                self._blink_times.append(timestamp_ms)
                self._durations.append(duration)
            self._closed_since = None

        self._samples.append((timestamp_ms, closed))
        horizon = timestamp_ms - self.perclos_window_ms
        while self._samples and self._samples[0][0] < horizon:
            self._samples.popleft()
        while self._blink_times and self._blink_times[0] < timestamp_ms - 60_000:
            self._blink_times.popleft()
        while len(self._durations) > len(self._blink_times):
            self._durations.popleft()

        closed_samples = sum(1 for _, c in self._samples if c)
        perclos = closed_samples / len(self._samples) if self._samples else 0.0
        span_min = min((self._samples[-1][0] - self._samples[0][0]) / 60_000, 1.0) if self._samples else 0.0
        rate = len(self._blink_times) / span_min if span_min > 0.05 else 0.0
        current = timestamp_ms - self._closed_since if self._closed_since is not None else 0
        return BlinkStats(
            blink_count=len(self._blink_times),
            last_blink_ms=self._blink_times[-1] if self._blink_times else None,
            last_blink_duration_ms=float(self._durations[-1]) if self._durations else 0.0,
            prolonged_count=self._prolonged,
            perclos=perclos,
            blink_rate_per_min=rate,
            mean_blink_ms=float(sum(self._durations) / len(self._durations)) if self._durations else 0.0,
            closed=closed,
            current_closure_ms=float(current),
        )

    def reset(self) -> None:
        self._closed_since = None
        self._blink_times.clear()
        self._durations.clear()
        self._samples.clear()
        self._prolonged = 0
