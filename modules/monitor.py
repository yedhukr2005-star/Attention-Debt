"""Background monitoring thread and the shared state the dashboard reads.

The thread is the only owner of the camera and the MediaPipe landmarker.
Streamlit reruns (and therefore can be multi-threaded) only ever read a
plain snapshot under a lock, which keeps MediaPipe single-threaded.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import cv2

from modules.baseline import Baseline, compute_baseline
from modules.camera import Camera, CameraError, PERMISSION_HINT
from modules.cognitive_score import CognitiveDriftScore, DriftResult
from modules.face_detection import FaceDetector, FaceModelError
from modules.metrics import FrameMetrics, PerceptionPipeline, WindowFeatures
from modules.overlay import draw_face_overlay, draw_status_badge, encode_jpeg
from modules.recommendations import BreakAdvisor, Recommendation
from modules.session_store import SessionRecord, SessionRecorder
from utils.config import (
    BLACK_FRAME_THRESHOLD,
    BREAK_SCORE_THRESHOLD,
    CALIBRATION_S,
    PROCESS_FPS,
    SCORE_WEIGHTS,
)

BLACK_FRAME_MESSAGE = (
    "The camera opened but is sending black frames, which usually means "
    "macOS has not granted camera permission to the terminal app running "
    "Streamlit. " + PERMISSION_HINT
)


@dataclass
class MonitorSnapshot:
    """Immutable-ish view of the monitor for the UI."""

    running: bool = False
    face_detected: bool = False
    fps: float = 0.0
    frame_jpeg: bytes | None = None
    error: str | None = None
    metrics: FrameMetrics = field(default_factory=FrameMetrics)
    window: WindowFeatures | None = None
    history: tuple[WindowFeatures, ...] = ()
    session_seconds: float = 0.0
    # Personal baseline / scoring.
    calibration_active: bool = False
    calibration_seconds: float = 0.0
    calibration_target_s: float = CALIBRATION_S
    baseline_ready: bool = False
    calibration_message: str | None = None
    drift: DriftResult = field(default_factory=DriftResult)
    recommendation: Recommendation | None = None
    score_history: tuple[tuple[float, float], ...] = ()
    saved_session: SessionRecord | None = None


class MonitorState:
    """Thread-safe container for the latest processed frame and stats."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot = MonitorSnapshot()

    def update(self, **changes) -> None:
        with self._lock:
            current = self._snapshot.__dict__.copy()
            current.update(changes)
            self._snapshot = MonitorSnapshot(**current)

    def read(self) -> MonitorSnapshot:
        with self._lock:
            return self._snapshot


class AttentionMonitor:
    """Owns the camera + face landmarker in a daemon thread."""

    def __init__(self, state: MonitorState | None = None) -> None:
        self.state = state or MonitorState()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        # Set by start_calibration() / set_baseline() from the UI thread.
        self._calibrate_request = False
        self._baseline: Baseline | None = None
        self._acknowledge_request = False
        self.break_threshold = float(BREAK_SCORE_THRESHOLD)

    def acknowledge_break(self) -> None:
        """Called from the UI when the user accepts the break suggestion."""
        self._acknowledge_request = True

    def set_break_threshold(self, threshold: float) -> None:
        self.break_threshold = float(threshold)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="attention-monitor", daemon=True)
        self._thread.start()

    def start_calibration(self) -> None:
        """Begin a fresh personal-baseline calibration on the next window."""
        self._calibrate_request = True
        self.state.update(
            calibration_message=None,
            baseline_ready=False,
            calibration_active=True,
            calibration_seconds=0.0,
        )

    def set_baseline(self, baseline: Baseline | None) -> None:
        self._baseline = baseline
        self.state.update(baseline_ready=baseline is not None)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._thread = None
        self.state.update(running=False, face_detected=False, fps=0.0)

    def _run(self) -> None:
        self.state.update(running=True, error=None)
        frame_interval = 1.0 / PROCESS_FPS
        pipeline = PerceptionPipeline()
        scorer = CognitiveDriftScore()
        advisor = BreakAdvisor()
        started = time.monotonic()
        baseline = self._baseline
        calibrating = False
        calibration_windows: list[WindowFeatures] = []
        calibration_started = 0.0
        score_history: list[tuple[float, float]] = []
        recorder = SessionRecorder()
        breaks_suggested = 0
        self.state.update(baseline_ready=baseline is not None, saved_session=None)
        try:
            with Camera() as camera, FaceDetector() as detector:
                last = time.monotonic()
                fps = 0.0
                black_streak = 0
                while not self._stop.is_set():
                    loop_start = time.monotonic()
                    frame = camera.read()
                    if frame is None:
                        self.state.update(error="Camera stopped returning frames.")
                        break

                    # A dark frame can be legitimate (lights off), so only
                    # warn after a sustained run of near-black frames.
                    black_streak = black_streak + 1 if frame.mean() < BLACK_FRAME_THRESHOLD else 0
                    if black_streak >= 30:
                        self.state.update(error=BLACK_FRAME_MESSAGE)
                        black_streak = 0
                    elif black_streak == 0:
                        self.state.update(error=None)

                    frame = cv2.flip(frame, 1)
                    height, width = frame.shape[:2]
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = detector.detect(rgb)

                    metrics = pipeline.process(
                        result.landmarks if result.detected else None,
                        width,
                        height,
                        result.timestamp_ms,
                    )
                    window = pipeline.maybe_close_window(loop_start)

                    # ---- Personal baseline / drift scoring ----
                    updates: dict = {}
                    if self._calibrate_request:
                        self._calibrate_request = False
                        calibrating = True
                        calibration_windows = []
                        calibration_started = loop_start
                        scorer.reset()
                    if calibrating:
                        if window is not None:
                            calibration_windows.append(window)
                        elapsed_cal = loop_start - calibration_started
                        updates.update(
                            calibration_active=True,
                            calibration_seconds=min(elapsed_cal, CALIBRATION_S),
                        )
                        if elapsed_cal >= CALIBRATION_S:
                            new_baseline = compute_baseline(
                                calibration_windows,
                                elapsed_cal,
                                SCORE_WEIGHTS,
                                created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                            )
                            calibrating = False
                            if new_baseline is not None:
                                baseline = new_baseline
                                self._baseline = new_baseline
                                scorer.reset()
                                updates.update(
                                    baseline_ready=True,
                                    calibration_message="Calibration complete.",
                                )
                            else:
                                updates.update(
                                    calibration_message=(
                                        "Calibration failed: not enough face time. "
                                        "Try again with better lighting."
                                    )
                                )
                        updates.update(calibration_active=calibrating)
                    elif window is not None and baseline is not None:
                        drift = scorer.update(window.as_dict(), baseline, window.t_s)
                        updates["drift"] = drift
                        score_history.append((window.t_s, drift.score))
                        updates["score_history"] = tuple(score_history)
                        if self._acknowledge_request:
                            self._acknowledge_request = False
                            advisor.acknowledge(window.t_s)
                        previous = self.state.read().recommendation
                        recommendation = advisor.update(
                            drift.score, window.t_s, self.break_threshold
                        )
                        updates["recommendation"] = recommendation
                        if recommendation is not None and (
                            previous is None or previous.level != recommendation.level
                        ):
                            breaks_suggested += 1
                        recorder.add_row(
                            window.t_s,
                            window,
                            drift.score,
                            drift.status,
                            recommendation.level if recommendation else 0,
                        )
                    elif window is not None:
                        updates["drift"] = DriftResult(status="calibrating")

                    if result.detected and result.landmarks is not None:
                        draw_face_overlay(frame, result.landmarks)
                        draw_status_badge(frame, "Face detected", "steady")
                    else:
                        draw_status_badge(frame, "No face", "no_face")

                    now = time.monotonic()
                    dt = now - last
                    last = now
                    if dt > 0:
                        fps = 0.8 * fps + 0.2 * (1.0 / dt) if fps else 1.0 / dt

                    self.state.update(
                        face_detected=result.detected,
                        fps=round(fps, 1),
                        frame_jpeg=encode_jpeg(frame),
                        metrics=metrics,
                        window=window if window is not None else self.state.read().window,
                        history=tuple(pipeline.history),
                        session_seconds=now - started,
                        **updates,
                    )

                    elapsed = time.monotonic() - loop_start
                    if elapsed < frame_interval:
                        self._stop.wait(frame_interval - elapsed)
        except (CameraError, FaceModelError) as exc:
            self.state.update(error=str(exc))
        except Exception as exc:  # keep the UI alive and show the reason
            self.state.update(error=f"Monitoring stopped: {exc}")
        finally:
            saved = recorder.finish(
                duration_s=time.monotonic() - started,
                breaks_suggested=breaks_suggested,
                baseline_windows=baseline.windows if baseline else 0,
            )
            self.state.update(
                running=False, face_detected=False, fps=0.0, saved_session=saved
            )
