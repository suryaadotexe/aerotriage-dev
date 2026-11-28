"""Reusable Streamlit UI badges, banners, and safe media display helpers."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from schemas import (
    DamageSeverityLevel,
    DataOrigin,
    MediaRecord,
    QualityStatus,
    ReliefPriorityTier,
)
from ui.styles import (
    PRIORITY_BADGE_STYLES,
    origin_badge_style,
    quality_status_style,
    severity_level_style,
    severity_score_style,
)


def render_badge_html(bg: str, fg: str, text: str) -> str:
    """Return a safe HTML pill badge string."""
    return (
        f"<span class='aero-badge' style='background:{bg};color:{fg};'>"
        f"{html.escape(text)}</span>"
    )


def render_provenance_badge(origin: DataOrigin) -> str:
    """Return HTML badge clearly separating uploaded and simulated records."""
    bg, fg, label = origin_badge_style(origin)
    return render_badge_html(bg, fg, label)


def render_severity_badge(
    *,
    score: float | None = None,
    level: DamageSeverityLevel | None = None,
) -> str:
    """Return an HTML severity badge with both colour and readable text label."""
    if level is not None:
        bg, fg, label = severity_level_style(level)
        return render_badge_html(bg, fg, label)
    bg, fg, label = severity_score_style(score)
    if score is None:
        return render_badge_html(bg, fg, "Not available (Insufficient evidence)")
    return render_badge_html(bg, fg, f"{score:.1f}/100 ({label})")


def render_priority_badge(
    score: float | None, tier: ReliefPriorityTier
) -> str:
    """Return a distinct prototype relief-priority badge (separate from severity)."""
    bg, fg, label = PRIORITY_BADGE_STYLES.get(
        tier, ("#4B5563", "#FFFFFF", "Insufficient Data")
    )
    if score is None or tier == ReliefPriorityTier.INSUFFICIENT_DATA:
        return render_badge_html(bg, fg, "Priority: Insufficient Data (Prototype)")
    return render_badge_html(bg, fg, f"Priority: {score:.1f}/100 — {label}")


def render_quality_badge(status: QualityStatus) -> str:
    """Return a readable image-quality classification badge."""
    bg, fg, label = quality_status_style(status)
    return render_badge_html(bg, fg, label)


def render_simulated_data_warning(context: str = "") -> None:
    """Render a prominent banner whenever simulated sample data is displayed."""
    extra = f" {html.escape(context)}" if context else ""
    st.markdown(
        "<div class='aero-sim-banner'>"
        "<strong>SIMULATED DEMONSTRATION DATA PRESENT:</strong> Records marked "
        "<em>SIMULATED DEMO DATA</em> contain illustrative Odisha locations and "
        "synthetic assessments for prototype demonstration only — they are not real "
        f"cyclone incidents, real GPS coordinates, or verified disaster evidence.{extra}"
        "</div>",
        unsafe_allow_html=True,
    )


def render_safe_media_image(
    media: MediaRecord | None,
    preserved_path_str: str,
    *,
    caption: str = "",
    width: int | None = None,
) -> bool:
    """Display an image safely without leaking OS paths or crashing on missing placeholders."""
    path = Path(preserved_path_str)
    is_sim = media is not None and media.origin == DataOrigin.SIMULATED

    if not path.is_file():
        if is_sim:
            st.info(
                f"Simulated metadata ({media.original_filename}) — no sample image file available on disk."
            )
        else:
            st.warning(
                f"Original image file is unavailable on disk ({media.original_filename if media else 'unknown file'})."
            )
        return False

    st.image(
        str(path),
        caption=caption or (media.original_filename if media else "Preserved image"),
        width=width if width is not None else "stretch",
    )
    return True


def render_original_download_button(
    media: MediaRecord | None,
    preserved_path_str: str,
    *,
    key: str,
) -> None:
    """Offer safe download access to the preserved original file without exposing server paths."""
    path = Path(preserved_path_str)
    if not path.is_file():
        return
    fname = media.original_filename if media is not None else path.name
    st.download_button(
        label=f"Download Preserved Original ({fname})",
        data=path.read_bytes(),
        file_name=fname,
        key=key,
    )
