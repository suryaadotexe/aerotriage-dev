"""Visual design tokens, severity/priority colour palettes, and CSS for AeroTriage Odisha."""

from __future__ import annotations

import streamlit as st

from schemas import DamageSeverityLevel, DataOrigin, QualityStatus, ReliefPriorityTier

SEVERITY_COLORS: dict[str, tuple[str, str, str]] = {
    # key -> (background, text, label)
    "major_severe": ("#FEE2E2", "#991B1B", "Major / Severe"),
    "moderate": ("#FFEDD5", "#9A3412", "Moderate"),
    "minor": ("#FEF9C3", "#854D0E", "Minor"),
    "none": ("#DCFCE7", "#166534", "None / Minimal"),
    "unavailable": ("#F3F4F6", "#374151", "Insufficient evidence"),
}

PRIORITY_BADGE_STYLES: dict[ReliefPriorityTier, tuple[str, str, str]] = {
    ReliefPriorityTier.CRITICAL: ("#7F1D1D", "#FFFFFF", "Critical (Prototype)"),
    ReliefPriorityTier.HIGH: ("#C2410C", "#FFFFFF", "High (Prototype)"),
    ReliefPriorityTier.MEDIUM: ("#A16207", "#FFFFFF", "Medium (Prototype)"),
    ReliefPriorityTier.LOW: ("#0F766E", "#FFFFFF", "Low (Prototype)"),
    ReliefPriorityTier.INSUFFICIENT_DATA: ("#4B5563", "#FFFFFF", "Insufficient Data"),
}


def severity_level_style(level: DamageSeverityLevel | None) -> tuple[str, str, str]:
    """Return (bg_hex, fg_hex, display_label) for a DamageSeverityLevel."""
    if level is None:
        return SEVERITY_COLORS["unavailable"]
    if level in {DamageSeverityLevel.MAJOR, DamageSeverityLevel.DESTROYED}:
        return "#FEE2E2", "#991B1B", level.value.title()
    if level == DamageSeverityLevel.MODERATE:
        return "#FFEDD5", "#9A3412", "Moderate"
    if level == DamageSeverityLevel.MINOR:
        return "#FEF9C3", "#854D0E", "Minor"
    return "#DCFCE7", "#166534", "None"


def severity_score_style(score: float | None) -> tuple[str, str, str]:
    """Return (bg_hex, fg_hex, band_label) matching the mapping AQI-style legend."""
    if score is None:
        return SEVERITY_COLORS["unavailable"]
    if score >= 75.0:
        return "#FEE2E2", "#991B1B", "Major / Severe"
    if score >= 50.0:
        return "#FFEDD5", "#9A3412", "Moderate"
    if score >= 25.0:
        return "#FEF9C3", "#854D0E", "Minor"
    return "#DCFCE7", "#166534", "None / Minimal"


def quality_status_style(status: QualityStatus) -> tuple[str, str, str]:
    """Return (bg_hex, fg_hex, label) for an ImageQualityAssessment status."""
    if status == QualityStatus.ANALYSABLE:
        return "#DCFCE7", "#166534", "Analysable"
    if status == QualityStatus.UNCERTAIN:
        return "#FEF9C3", "#854D0E", "Uncertain — Review Required"
    return "#FEE2E2", "#991B1B", "Unusable — Assessment Skipped"


def origin_badge_style(origin: DataOrigin) -> tuple[str, str, str]:
    """Return (bg_hex, fg_hex, label) distinguishing uploaded vs simulated provenance."""
    if origin == DataOrigin.SIMULATED:
        return "#FEF3C7", "#92400E", "SIMULATED DEMO DATA"
    return "#DBEAFE", "#1E40AF", "UPLOADED RECORD"


def inject_custom_css() -> None:
    """Apply clean disaster-response dashboard styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #0F172A;
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span {
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] button {
            background-color: #1E293B;
            color: #F8FAFC;
            border: 1px solid #475569;
        }
        [data-testid="stSidebar"] button:hover {
            background-color: #334155;
            border-color: #94A3B8;
        }
        [data-testid="stSidebar"] [data-testid="stAlert"] p,
        [data-testid="stSidebar"] [data-testid="stAlert"] span,
        [data-testid="stSidebar"] [data-testid="stAlert"] code {
            color: #14532D;
        }
        .aero-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .aero-badge {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 8px;
            font-size: 0.78rem;
            font-weight: 600;
            line-height: 1.4;
            margin: 0.15rem 0.35rem 0.2rem 0;
        }
        .aero-sim-banner {
            background-color: #FFFBEB;
            border: 1px solid #F59E0B;
            border-left: 4px solid #D97706;
            color: #92400E;
            padding: 0.75rem 1rem;
            border-radius: 6px;
            margin-bottom: 1rem;
            font-size: 0.92rem;
        }
        .aero-section-title {
            color: #0F172A;
            font-weight: 700;
            border-bottom: 2px solid #E2E8F0;
            padding-bottom: 0.35rem;
            margin-top: 0.5rem;
            margin-bottom: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
