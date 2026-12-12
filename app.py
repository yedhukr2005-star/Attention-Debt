"""ATTENTION DEBT - Personalised Cognitive Overload Detection System.

Run with:  streamlit run app.py

Video sources:
1. Server webcam (OpenCV) - needs macOS camera permission for the terminal.
2. Browser camera (st.camera_input) - uses the browser's permission, so it
   also works when the terminal app is not authorised.
"""
from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from dashboard.charts import behaviour_timeseries, head_timeseries, score_timeseries
from dashboard.components import drift_gauge, kpi_card, render_status
from dashboard.history import render_history
from modules.baseline import Baseline
from modules.cognitive_score import DriftResult
from modules.face_detection import FaceDetector
from modules.metrics import PerceptionPipeline
from modules.monitor import AttentionMonitor
from modules.overlay import draw_face_overlay, draw_status_badge
from modules.recommendations import Recommendation
from utils.config import BREAK_SCORE_THRESHOLD, UI_REFRESH_MS

st.set_page_config(
    page_title="ATTENTION DEBT",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_monitor() -> AttentionMonitor:
    if "monitor" not in st.session_state:
        monitor = AttentionMonitor()
        # Restore a saved baseline so scoring works across app restarts.
        saved = Baseline.load()
        if saved is not None:
            monitor.set_baseline(saved)
        st.session_state.monitor = monitor
    return st.session_state.monitor


@st.cache_resource
def get_snapshot_detector() -> FaceDetector:
    """IMAGE-mode detector used by the browser snapshot fallback."""
    from mediapipe.tasks.python import vision

    return FaceDetector(running_mode=vision.RunningMode.IMAGE)


@st.cache_resource
def get_snapshot_pipeline() -> PerceptionPipeline:
    return PerceptionPipeline()


def annotate_snapshot(rgb: np.ndarray) -> tuple[np.ndarray, bool, str]:
    """Run the landmarker on one browser snapshot and draw the overlay."""
    result = get_snapshot_detector().detect(rgb)
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    summary = ""
    if result.detected and result.landmarks is not None:
        draw_face_overlay(frame, result.landmarks)
        draw_status_badge(frame, "Face detected", "steady")
        height, width = rgb.shape[:2]
        metrics = get_snapshot_pipeline().process(
            result.landmarks, width, height, result.timestamp_ms
        )
        summary = (
            f"EAR {metrics.ear:.2f} · gaze ({metrics.gaze_x:+.2f}, {metrics.gaze_y:+.2f}) · "
            f"yaw {metrics.yaw:+.1f}° pitch {metrics.pitch:+.1f}° roll {metrics.roll:+.1f}° · "
            f"mouth {metrics.mar:.2f}"
        )
    else:
        draw_status_badge(frame, "No face", "no_face")
    return frame, result.detected, summary


def format_duration(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def render_break_card(rec: Recommendation) -> None:
    """Coloured break suggestion with an acknowledge button."""
    colour = "#F59E0B" if rec.level == 1 else "#EF4444"
    st.markdown(
        f"""
        <div style="background:{colour}18;border:1px solid {colour}66;
                    border-left:6px solid {colour};border-radius:12px;
                    padding:14px 18px;margin:8px 0;">
          <div style="color:{colour};font-weight:700;font-size:1.05rem;">
            ☕ {rec.title}</div>
          <div style="color:#E6EAF2;margin-top:4px;">{rec.message}</div>
          <div style="color:#94A3B8;font-size:0.8rem;margin-top:6px;">
            Drift score {rec.score:.0f} · suggested rest {rec.rest_minutes} min</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button(f"✔ I'm taking the {rec.rest_minutes}-min break", key="ack_break"):
        monitor.acknowledge_break()
        st.rerun()


monitor = get_monitor()

with st.sidebar:
    st.markdown("## 🧠 ATTENTION DEBT")
    st.caption("Personalised cognitive overload detection")
    st.divider()
    if monitor.running:
        if st.button("⏹ Stop monitoring", width="stretch"):
            monitor.stop()
            st.rerun()
        if st.button("🎯 Recalibrate baseline", width="stretch"):
            monitor.start_calibration()
            st.rerun()
    else:
        if st.button("▶ Start monitoring", type="primary", width="stretch"):
            monitor.start()
            st.rerun()
    st.divider()
    threshold = st.slider(
        "Break threshold",
        min_value=20,
        max_value=80,
        value=int(BREAK_SCORE_THRESHOLD),
        step=5,
        help="Drift score that must stay exceeded for 60 s before a break is "
        "suggested. A score 25 points higher suggests a 20-minute break.",
    )
    monitor.set_break_threshold(float(threshold))
    st.caption(f"10-min break at {threshold} · 20-min break at {threshold + 25}")
    st.divider()
    st.caption(
        "All processing happens locally. Video frames are analysed in memory "
        "and never stored."
    )

st.title("Live attention monitor")
st.caption(
    "Phase 2 - personal baseline + Cognitive Drift Score. "
    "Behavioural estimation only; not a medical diagnostic tool."
)

col_feed, col_stats = st.columns([3, 1], gap="large")


@st.fragment(run_every=UI_REFRESH_MS / 1000)
def live_panel() -> None:
    snap = monitor.state.read()
    m = snap.metrics
    drift: DriftResult = snap.drift
    with col_feed:
        if snap.frame_jpeg is not None:
            st.image(snap.frame_jpeg, channels="BGR", width="stretch")
        else:
            st.info("Press **Start monitoring** in the sidebar to open the webcam.")

        if snap.calibration_active:
            st.progress(
                min(snap.calibration_seconds / snap.calibration_target_s, 1.0),
                text=f"Calibrating your baseline: {snap.calibration_seconds:.0f} / "
                f"{snap.calibration_target_s:.0f} s - sit normally and look at the screen",
            )
        elif not snap.baseline_ready:
            st.warning(
                "No personal baseline yet. Start monitoring and press "
                "**Recalibrate baseline** (60 s)."
            )
        if snap.calibration_message:
            st.success(snap.calibration_message)
        if snap.error:
            st.error(snap.error)
        if snap.recommendation is not None:
            render_break_card(snap.recommendation)
        if snap.saved_session is not None:
            saved = snap.saved_session
            st.caption(
                f"💾 Last session saved: {saved.session_id} · "
                f"{saved.rows} rows · peak score {saved.peak_score:.0f}"
            )

    with col_stats:
        st.markdown(
            drift_gauge(drift.score, drift.status), unsafe_allow_html=True
        )
        render_status(drift.status)
        st.caption(drift.explanation())
        st.markdown(
            kpi_card("Session", format_duration(snap.session_seconds)),
            unsafe_allow_html=True,
        )
        st.markdown(
            kpi_card("Blink rate", f"{m.blink_rate_per_min:.0f}/min",
                     f"PERCLOS {m.perclos * 100:.0f}%"),
            unsafe_allow_html=True,
        )
        st.markdown(
            kpi_card("Gaze spread", f"{m.gaze_dispersion:.2f}",
                     f"Head motion {m.head_motion:.1f}°"),
            unsafe_allow_html=True,
        )
        st.markdown(
            kpi_card("Indicators", f"{drift.indicators}",
                     f"gate {drift.gate:.2f} · FPS {snap.fps:.1f}"),
            unsafe_allow_html=True,
        )


live_panel()

# Time-series analytics for the current session.
snap_all = monitor.state.read()
tab_score, tab_behaviour, tab_head = st.tabs(
    ["Drift score", "Behaviour", "Head movement"]
)
with tab_score:
    st.plotly_chart(
        score_timeseries(list(snap_all.score_history), monitor.break_threshold),
        width="stretch",
    )
with tab_behaviour:
    if snap_all.history:
        st.plotly_chart(behaviour_timeseries(snap_all.history), width="stretch")
    else:
        st.info("Charts appear after the first seconds of monitoring.")
with tab_head:
    if snap_all.history:
        st.plotly_chart(head_timeseries(snap_all.history), width="stretch")
    else:
        st.info("Charts appear after the first seconds of monitoring.")

with st.expander("Camera blocked? Use the browser camera instead", expanded=False):
    st.caption(
        "This path uses your browser's camera permission, so it works even when "
        "the terminal app cannot access the camera."
    )
    snapshot = st.camera_input("Take a snapshot", key="browser_snapshot")
    if snapshot is not None:
        file_bytes = np.frombuffer(snapshot.getvalue(), dtype=np.uint8)
        bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        annotated, detected, summary = annotate_snapshot(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        st.image(annotated, channels="BGR", width="stretch")
        st.caption(summary if detected else "No face found in the snapshot.")

st.divider()
st.subheader("📁 Session history")
render_history()
