"""Small reusable UI pieces for the ATTENTION DEBT dashboard."""
from __future__ import annotations

import streamlit as st

from utils.config import STATUS_COLORS, STATUS_LABELS


def status_pill(status: str) -> str:
    """Return HTML for a coloured status pill."""
    colour = STATUS_COLORS.get(status, "#64748B")
    label = STATUS_LABELS.get(status, status.replace("_", " ").title())
    return (
        f'<span style="display:inline-block;padding:6px 14px;border-radius:999px;'
        f'background:{colour}22;color:{colour};border:1px solid {colour}66;'
        f'font-weight:600;font-size:0.95rem;">● {label}</span>'
    )


def drift_gauge(score: float, status: str) -> str:
    """Return HTML for a horizontal 0-100 gauge."""
    colour = STATUS_COLORS.get(status, "#64748B")
    pct = max(0.0, min(score, 100.0))
    return f"""
    <div style="margin:0.4rem 0 0.2rem 0;">
      <div style="display:flex;justify-content:space-between;align-items:baseline;">
        <span style="font-size:2.6rem;font-weight:700;color:{colour};">{pct:.0f}</span>
        <span style="color:#94A3B8;font-size:0.85rem;">Cognitive Drift Score / 100</span>
      </div>
      <div style="height:10px;border-radius:999px;background:#1E293B;overflow:hidden;">
        <div style="width:{pct}%;height:100%;background:{colour};
                    transition:width 0.4s ease;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;color:#64748B;
                  font-size:0.7rem;margin-top:2px;">
        <span>0 steady</span><span>40</span><span>65</span><span>100</span>
      </div>
    </div>
    """


def kpi_card(label: str, value: str, hint: str = "") -> str:
    return f"""
    <div style="background:#131A26;border:1px solid #1E293B;border-radius:14px;
                padding:12px 16px;margin-bottom:10px;">
      <div style="color:#94A3B8;font-size:0.78rem;text-transform:uppercase;
                  letter-spacing:0.06em;">{label}</div>
      <div style="color:#E6EAF2;font-size:1.5rem;font-weight:650;line-height:1.3;">{value}</div>
      <div style="color:#64748B;font-size:0.75rem;">{hint}</div>
    </div>
    """


def render_status(status: str) -> None:
    st.markdown(status_pill(status), unsafe_allow_html=True)
