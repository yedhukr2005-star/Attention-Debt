"""Phase 2 tests: personal baseline and the Cognitive Drift Score."""
from __future__ import annotations

import numpy as np
import pytest

from modules.baseline import (
    Baseline,
    check_calibration_quality,
    compute_baseline,
)
from modules.cognitive_score import CognitiveDriftScore, status_for_score
from modules.metrics import WindowFeatures
from utils.config import SCORE_WEIGHTS


def _window(t: float, **overrides) -> WindowFeatures:
    values = dict(
        face_ratio=1.0,
        blink_rate_per_min=16.0,
        mean_blink_ms=140.0,
        perclos=0.08,
        prolonged_closures=0,
        gaze_dispersion=0.25,
        head_motion=1.2,
        head_away_ratio=0.05,
        mar_mean=0.12,
        yawns=0,
        ear_mean=0.30,
    )
    values.update(overrides)
    return WindowFeatures(t_s=t, **values)


def _calibration(n: int = 45, **overrides) -> list[WindowFeatures]:
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        noise = dict(
            blink_rate_per_min=16 + rng.normal(0, 1.5),
            perclos=max(0.0, 0.08 + rng.normal(0, 0.01)),
            gaze_dispersion=0.25 + rng.normal(0, 0.02),
            head_motion=1.2 + rng.normal(0, 0.1),
            mar_mean=0.12 + rng.normal(0, 0.01),
        )
        noise.update(overrides)
        out.append(_window(float(i), **noise))
    return out


def test_quality_gate_rejects_too_few_windows():
    quality = check_calibration_quality(_calibration(10))
    assert not quality.ok
    assert any("usable seconds" in r for r in quality.reasons)


def test_quality_gate_rejects_low_face_ratio():
    windows = [_window(float(i), face_ratio=0.3) for i in range(45)]
    quality = check_calibration_quality(windows)
    assert not quality.ok
    assert any("Face was visible" in r for r in quality.reasons)


def test_warmup_seconds_are_excluded():
    windows = _calibration(45)
    quality = check_calibration_quality(windows)
    assert quality.ok
    assert quality.windows == 40  # 45 windows minus 5 s warm-up


def test_compute_baseline_uses_median_and_mad():
    windows = _calibration(45)
    baseline = compute_baseline(windows, duration_s=45, weights=SCORE_WEIGHTS)
    assert baseline is not None
    assert 15 < baseline.center["blink_rate_per_min"] < 17
    assert baseline.spread["blink_rate_per_min"] >= 2.0  # floor applied
    # Weights cover the scored features present in the data; optional ones
    # such as audio_deviation are dropped when their feature is absent.
    assert set(baseline.weights) == set(SCORE_WEIGHTS) - {"audio_deviation"}
    assert set(baseline.weights) <= set(baseline.center)


def test_baseline_save_load_roundtrip(tmp_path):
    baseline = compute_baseline(_calibration(45), 45, SCORE_WEIGHTS)
    baseline.save(tmp_path)
    loaded = Baseline.load("default", tmp_path)
    assert loaded is not None
    assert loaded.center == baseline.center
    assert loaded.spread == baseline.spread


def test_score_stays_low_when_behaviour_matches_baseline():
    baseline = compute_baseline(_calibration(45), 45, SCORE_WEIGHTS)
    scorer = CognitiveDriftScore()
    for t in range(1, 31):
        result = scorer.update(_window(float(t)).as_dict(), baseline, float(t))
    assert result.score < 20
    assert result.indicators == 0


def test_score_rises_with_multiple_sustained_deviations():
    baseline = compute_baseline(_calibration(45), 45, SCORE_WEIGHTS)
    scorer = CognitiveDriftScore()
    tired = _window(0, perclos=0.5, blink_rate_per_min=40, gaze_dispersion=0.9,
                    head_motion=6.0, mar_mean=0.4)
    for t in range(1, 121):
        result = scorer.update(tired.as_dict(), baseline, float(t))
    assert result.score > 40
    assert result.indicators >= 4
    assert result.gate > 0.9
    assert "deviations" in result.explanation()


def test_single_indicator_cannot_drive_the_score():
    baseline = compute_baseline(_calibration(45), 45, SCORE_WEIGHTS)
    scorer = CognitiveDriftScore()
    only_perclos = _window(0, perclos=0.5)
    for t in range(1, 121):
        result = scorer.update(only_perclos.as_dict(), baseline, float(t))
    assert result.indicators == 1
    assert result.score < 25


def test_smoothing_limits_sudden_jumps():
    baseline = compute_baseline(_calibration(45), 45, SCORE_WEIGHTS)
    scorer = CognitiveDriftScore()
    scorer.update(_window(0).as_dict(), baseline, 0.0)
    tired = _window(1, perclos=0.6, gaze_dispersion=1.0, head_motion=8.0, mar_mean=0.5)
    first = scorer.update(tired.as_dict(), baseline, 1.0)
    # One second of extreme input must not reach the raw score.
    assert first.score < first.raw_score / 2


def test_low_and_high_blink_rates_both_count_as_deviation():
    baseline = compute_baseline(_calibration(45), 45, SCORE_WEIGHTS)
    scorer = CognitiveDriftScore()
    fastest = scorer.update(_window(1, blink_rate_per_min=60).as_dict(), baseline, 1.0)
    slowest = scorer.update(_window(2, blink_rate_per_min=0).as_dict(), baseline, 2.0)
    by_name = {c.name: c for c in fastest.contributions}
    assert by_name["blink_rate_per_min"].direction == "above"
    by_name = {c.name: c for c in slowest.contributions}
    assert by_name["blink_rate_per_min"].direction == "below"
    assert by_name["blink_rate_per_min"].magnitude > 0.5


@pytest.mark.parametrize(
    "score,expected",
    [(0, "steady"), (19.9, "steady"), (20, "eye_strain"), (45, "attention"), (80, "fatigue")],
)
def test_status_bands(score, expected):
    assert status_for_score(score) == expected


def test_missing_features_are_skipped():
    baseline = compute_baseline(_calibration(45), 45, SCORE_WEIGHTS)
    scorer = CognitiveDriftScore()
    partial = {"perclos": 0.1}
    result = scorer.update(partial, baseline, 1.0)
    assert [c.name for c in result.contributions] == ["perclos"]
