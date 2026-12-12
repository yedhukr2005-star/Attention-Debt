"""Plotly figures for the ATTENTION DEBT dashboard (dark theme)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from modules.metrics import WindowFeatures
from utils.config import BREAK_SCORE_THRESHOLD

BG = "#0B0F17"
GRID = "#1E293B"
TEXT = "#94A3B8"
ACCENT = "#7C5CFF"
COLORS = ["#7C5CFF", "#22D3EE", "#F59E0B", "#EF4444", "#22C55E", "#EC4899", "#A3E635"]


def _layout(fig: go.Figure, height: int = 300, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#E6EAF2")),
        height=height,
        margin=dict(l=10, r=10, t=40 if title else 10, b=10),
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color=TEXT, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, title_text="seconds into session")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def history_frame(history: tuple[WindowFeatures, ...] | list[WindowFeatures]) -> pd.DataFrame:
    rows = [{"t_s": w.t_s, **w.as_dict()} for w in history]
    return pd.DataFrame(rows)


def behaviour_timeseries(history) -> go.Figure:
    """Blink rate, PERCLOS and gaze dispersion over the session."""
    df = history_frame(history)
    fig = go.Figure()
    series = [
        ("blink_rate_per_min", "Blink rate /min"),
        ("perclos", "PERCLOS (×100)"),
        ("gaze_dispersion", "Gaze spread"),
    ]
    for i, (column, label) in enumerate(series):
        if column not in df:
            continue
        values = df[column] * 100 if column == "perclos" else df[column]
        fig.add_trace(
            go.Scatter(
                x=df["t_s"], y=values, name=label, mode="lines",
                line=dict(color=COLORS[i], width=2),
            )
        )
    return _layout(fig, title="Behavioural indicators over time")


def head_timeseries(history) -> go.Figure:
    df = history_frame(history)
    fig = go.Figure()
    if "head_motion" in df:
        fig.add_trace(
            go.Scatter(
                x=df["t_s"], y=df["head_motion"], name="Head motion (°/frame)",
                line=dict(color=COLORS[1], width=2),
            )
        )
    if "head_away_ratio" in df:
        fig.add_trace(
            go.Scatter(
                x=df["t_s"], y=df["head_away_ratio"] * 100,
                name="Head away (% of window)",
                line=dict(color=COLORS[2], width=2), yaxis="y2",
            )
        )
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False,
                                 title="away %", color=TEXT))
    return _layout(fig, title="Head movement")


def score_timeseries(scores: list[tuple[float, float]], threshold: float = BREAK_SCORE_THRESHOLD) -> go.Figure:
    """Smoothed drift score over time with the break threshold band."""
    fig = go.Figure()
    if scores:
        t, s = zip(*scores)
        fig.add_trace(
            go.Scatter(
                x=t, y=s, name="Drift score", mode="lines",
                line=dict(color=ACCENT, width=2.5), fill="tozeroy",
                fillcolor="rgba(124,92,255,0.12)",
            )
        )
    fig.add_hline(
        y=threshold, line_dash="dash", line_color="#F59E0B",
        annotation_text=f"break threshold {threshold:.0f}",
        annotation_font_color="#F59E0B",
    )
    fig.add_hline(y=threshold + 25, line_dash="dot", line_color="#EF4444",
                  annotation_text="20-min tier", annotation_font_color="#EF4444")
    fig.update_yaxes(range=[0, 100])
    return _layout(fig, title="Personal Cognitive Drift Score")
