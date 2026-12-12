"""Phase 3 tests: break recommendations and chart building."""
from __future__ import annotations

from dashboard.charts import behaviour_timeseries, history_frame, score_timeseries
from modules.metrics import WindowFeatures
from modules.recommendations import BreakAdvisor


def _feed(advisor: BreakAdvisor, score: float, start: int, seconds: int, threshold: float = 40.0):
    result = None
    for t in range(start, start + seconds):
        result = advisor.update(score, float(t), threshold)
    return result


def test_no_break_before_sustain_period():
    advisor = BreakAdvisor()
    rec = _feed(advisor, 55.0, start=0, seconds=59)
    assert rec is None


def test_tier1_break_after_sustained_threshold():
    advisor = BreakAdvisor()
    rec = _feed(advisor, 45.0, start=0, seconds=61)
    assert rec is not None
    assert rec.level == 1
    assert rec.rest_minutes == 10
    assert "10-minute" in rec.message


def test_tier2_break_for_high_score():
    advisor = BreakAdvisor()
    rec = _feed(advisor, 70.0, start=0, seconds=61)
    assert rec is not None
    assert rec.level == 2
    assert rec.rest_minutes == 20


def test_escalation_after_tier1_alerts_immediately():
    advisor = BreakAdvisor()
    _feed(advisor, 45.0, start=0, seconds=61)
    rec = _feed(advisor, 70.0, start=61, seconds=2)
    assert rec is not None and rec.level == 2


def test_acknowledge_starts_cooldown_but_escalation_still_alerts():
    advisor = BreakAdvisor(cooldown_s=300)
    _feed(advisor, 45.0, start=0, seconds=61)
    advisor.acknowledge(61.0)
    assert advisor.active is None
    # Same tier during cooldown: no repeat.
    assert _feed(advisor, 45.0, start=62, seconds=30) is None
    # The sustain timer restarts after acknowledgement, but a higher tier
    # is still allowed during the cooldown once it is sustained again.
    rec = _feed(advisor, 75.0, start=92, seconds=61)
    assert rec is not None and rec.level == 2


def test_alternating_score_never_triggers():
    advisor = BreakAdvisor(sustain_s=10)
    seen = [
        advisor.update(50.0 if t % 2 == 0 else 20.0, float(t), 40.0)
        for t in range(60)
    ]
    # Dropping below threshold - hysteresis resets the sustain timer every
    # other second, so no break is ever suggested.
    assert all(r is None for r in seen)


def test_card_clears_only_after_hysteresis():
    advisor = BreakAdvisor(hysteresis=5.0)
    _feed(advisor, 45.0, start=0, seconds=61)
    assert advisor.active is not None
    # Inside the hysteresis band the card stays.
    advisor.update(37.0, 62.0, 40.0)
    assert advisor.active is not None
    # Below threshold - hysteresis it clears.
    advisor.update(30.0, 63.0, 40.0)
    assert advisor.active is None


def test_threshold_is_configurable():
    advisor = BreakAdvisor()
    assert _feed(advisor, 45.0, start=0, seconds=61, threshold=60.0) is None
    rec = _feed(advisor, 45.0, start=61, seconds=61, threshold=30.0)
    assert rec is not None and rec.level == 1


def test_score_never_flaps_between_windows():
    advisor = BreakAdvisor(sustain_s=10)
    # A score hovering just under the threshold must not create a card.
    seen = [advisor.update(38.0, float(t), 40.0) for t in range(60)]
    assert all(r is None for r in seen)


def _history() -> tuple[WindowFeatures, ...]:
    return tuple(
        WindowFeatures(
            t_s=float(i), face_ratio=1.0, blink_rate_per_min=16 + i * 0.1,
            mean_blink_ms=140, perclos=0.08, prolonged_closures=0,
            gaze_dispersion=0.25, head_motion=1.0, head_away_ratio=0.0,
            mar_mean=0.12, yawns=0, ear_mean=0.3,
        )
        for i in range(20)
    )


def test_history_frame_and_charts_build():
    df = history_frame(_history())
    assert len(df) == 20 and "perclos" in df

    fig = behaviour_timeseries(_history())
    assert len(fig.data) == 3
    names = [trace.name for trace in fig.data]
    assert "PERCLOS (×100)" in names

    head = behaviour_timeseries(_history())
    assert head.layout.paper_bgcolor == "#0B0F17"


def test_score_chart_draws_threshold_lines():
    fig = score_timeseries([(0, 5), (10, 25), (20, 55)], threshold=40)
    assert len(fig.data) == 1
    assert sum(1 for shape in fig.layout.shapes if shape.type == "line") == 2
