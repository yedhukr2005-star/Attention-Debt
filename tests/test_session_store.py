"""Phase 3 tests: session persistence and history."""
from __future__ import annotations

import pandas as pd

from modules.metrics import WindowFeatures
from modules.session_store import (
    SessionRecorder,
    delete_session,
    list_sessions,
    load_session,
)


def _window(t: float) -> WindowFeatures:
    return WindowFeatures(
        t_s=t, face_ratio=1.0, blink_rate_per_min=16.0, mean_blink_ms=140.0,
        perclos=0.08, prolonged_closures=0, gaze_dispersion=0.25,
        head_motion=1.2, head_away_ratio=0.0, mar_mean=0.12, yawns=0,
        ear_mean=0.30,
    )


def _recorded(tmp_path, rows: int = 5) -> SessionRecorder:
    recorder = SessionRecorder(directory=tmp_path)
    for i in range(rows):
        recorder.add_row(float(i), _window(float(i)), score=10.0 + i * 5,
                         status="steady", recommendation_level=1 if i == 4 else 0)
    return recorder


def test_recorder_writes_csv_and_json(tmp_path):
    record = _recorded(tmp_path).finish(duration_s=5.0, breaks_suggested=1,
                                       baseline_windows=40)
    assert record is not None
    assert (tmp_path / f"{record.session_id}.csv").exists()
    assert (tmp_path / f"{record.session_id}.json").exists()
    assert record.rows == 5
    assert record.peak_score == 30.0
    assert record.mean_score == 20.0
    assert record.breaks_suggested == 1


def test_recorder_saves_only_once(tmp_path):
    recorder = _recorded(tmp_path)
    assert recorder.finish(5.0) is not None
    assert recorder.finish(6.0) is None  # idempotent


def test_empty_session_is_not_saved(tmp_path):
    assert SessionRecorder(directory=tmp_path).finish(0.0) is None
    assert list_sessions(tmp_path) == []


def test_list_and_load_session(tmp_path):
    record = _recorded(tmp_path).finish(5.0)
    sessions = list_sessions(tmp_path)
    assert [s.session_id for s in sessions] == [record.session_id]
    df = load_session(record.session_id, tmp_path)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 5
    assert {"t_s", "score", "status", "break_level", "perclos"} <= set(df.columns)


def test_corrupt_metadata_is_skipped(tmp_path):
    _recorded(tmp_path).finish(5.0)
    (tmp_path / "broken.json").write_text("{not json")
    assert len(list_sessions(tmp_path)) == 1


def test_delete_session_removes_both_files(tmp_path):
    record = _recorded(tmp_path).finish(5.0)
    delete_session(record.session_id, tmp_path)
    assert list_sessions(tmp_path) == []
    assert load_session(record.session_id, tmp_path) is None
