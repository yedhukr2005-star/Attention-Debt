"""Session-history view: table of past sessions and a drill-down."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.session_store import delete_session, list_sessions, load_session


def _history_chart(df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["t_s"], y=df["score"], name="Drift score", mode="lines",
            line=dict(color="#7C5CFF", width=2), fill="tozeroy",
            fillcolor="rgba(124,92,255,0.12)",
        )
    )
    breaks = df[df.get("break_level", 0) > 0]
    if not breaks.empty:
        fig.add_trace(
            go.Scatter(
                x=breaks["t_s"], y=breaks["score"], name="Break suggested",
                mode="markers", marker=dict(color="#F59E0B", size=9, symbol="diamond"),
            )
        )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#E6EAF2")),
        height=280,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="#0B0F17",
        plot_bgcolor="#0B0F17",
        font=dict(color="#94A3B8", size=12),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor="#1E293B", title_text="seconds into session")
    fig.update_yaxes(gridcolor="#1E293B", range=[0, 100])
    return fig


def render_history() -> None:
    sessions = list_sessions()
    if not sessions:
        st.info(
            "No saved sessions yet. Sessions are saved automatically when you "
            "stop monitoring."
        )
        return

    table = pd.DataFrame(
        [
            {
                "Session": s.session_id,
                "Started": s.started_at,
                "Duration (min)": round(s.duration_s / 60, 1),
                "Peak score": s.peak_score,
                "Mean score": s.mean_score,
                "Breaks": s.breaks_suggested,
                "Rows": s.rows,
            }
            for s in sessions
        ]
    )
    st.dataframe(table, width="stretch", hide_index=True)

    selected = st.selectbox(
        "Inspect a session", [s.session_id for s in sessions], key="history_select"
    )
    df = load_session(selected)
    if df is not None:
        st.plotly_chart(_history_chart(df, f"Session {selected}"), width="stretch")
        with st.expander("Raw per-second data (CSV)"):
            st.dataframe(df, width="stretch", hide_index=True)
        if st.button("🗑 Delete this session", key="delete_session"):
            delete_session(selected)
            st.rerun()
