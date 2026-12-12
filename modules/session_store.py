"""Session persistence and history.

Each monitoring session is stored as two files in ``data/sessions``:

* ``<id>.csv``  - one row per second: window features, drift score, status
* ``<id>.json`` - metadata: start/end, duration, baseline summary, peak score

Only numeric behavioural features are stored. Video frames are never saved.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from utils.config import SESSION_DIR

FEATURE_COLUMNS = [
    "face_ratio",
    "blink_rate_per_min",
    "mean_blink_ms",
    "perclos",
    "prolonged_closures",
    "gaze_dispersion",
    "head_motion",
    "head_away_ratio",
    "mar_mean",
    "yawns",
    "ear_mean",
]


@dataclass
class SessionRecord:
    session_id: str
    started_at: str
    profile: str = "default"
    ended_at: str | None = None
    duration_s: float = 0.0
    peak_score: float = 0.0
    mean_score: float = 0.0
    breaks_suggested: int = 0
    baseline_windows: int = 0
    rows: int = 0
    notes: str = ""

    @property
    def csv_path(self) -> Path:
        return SESSION_DIR / f"{self.session_id}.csv"

    @property
    def json_path(self) -> Path:
        return SESSION_DIR / f"{self.session_id}.json"


class SessionRecorder:
    """Collects one-second rows during a session and writes them on stop."""

    def __init__(self, profile: str = "default", directory: Path = SESSION_DIR) -> None:
        self.directory = directory
        self.record = SessionRecord(
            session_id=time.strftime("%Y%m%d-%H%M%S"),
            started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            profile=profile,
        )
        self._rows: list[dict] = []
        self._saved = False

    def add_row(
        self,
        t_s: float,
        window,
        score: float,
        status: str,
        recommendation_level: int = 0,
    ) -> None:
        row = {"t_s": round(t_s, 1), "score": round(score, 1), "status": status,
               "break_level": recommendation_level}
        for column in FEATURE_COLUMNS:
            row[column] = round(float(getattr(window, column, 0.0)), 4)
        self._rows.append(row)

    def finish(self, duration_s: float, breaks_suggested: int = 0,
              baseline_windows: int = 0) -> SessionRecord | None:
        """Write CSV + JSON once. Returns None if there was nothing to save."""
        if self._saved or not self._rows:
            return None
        self._saved = True
        scores = [row["score"] for row in self._rows]
        self.record.ended_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self.record.duration_s = round(duration_s, 1)
        self.record.peak_score = max(scores)
        self.record.mean_score = round(sum(scores) / len(scores), 1)
        self.record.breaks_suggested = breaks_suggested
        self.record.baseline_windows = baseline_windows
        self.record.rows = len(self._rows)

        self.directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self._rows).to_csv(self.directory / f"{self.record.session_id}.csv", index=False)
        (self.directory / f"{self.record.session_id}.json").write_text(
            json.dumps(asdict(self.record), indent=2)
        )
        return self.record


def list_sessions(directory: Path = SESSION_DIR) -> list[SessionRecord]:
    """All saved sessions, newest first."""
    if not directory.exists():
        return []
    records = []
    for path in sorted(directory.glob("*.json"), reverse=True):
        try:
            records.append(SessionRecord(**json.loads(path.read_text())))
        except (json.JSONDecodeError, TypeError):
            continue  # skip a corrupt file rather than break the history page
    return records


def load_session(session_id: str, directory: Path = SESSION_DIR) -> pd.DataFrame | None:
    path = directory / f"{session_id}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def delete_session(session_id: str, directory: Path = SESSION_DIR) -> None:
    for suffix in (".csv", ".json"):
        path = directory / f"{session_id}{suffix}"
        path.unlink(missing_ok=True)
