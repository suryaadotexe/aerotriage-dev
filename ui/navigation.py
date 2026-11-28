"""Sidebar navigation, credential status, and demo-seeding controls."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import AppConfig
from data.sample_odisha import seed_simulated_sample_data

PAGES: tuple[str, ...] = (
    "Overview",
    "Feed Images for a Report",
    "Location Comparison",
    "Damage Reports",
    "Human Verification Centre",
    "Geographic Map",
    "Live Disaster Reports — Coming Soon",
)


def init_navigation_state() -> None:
    """Initialize Streamlit session_state keys safely across reruns."""
    if "pending_page" in st.session_state:
        pending = st.session_state.pop("pending_page")
        if pending in PAGES:
            st.session_state["active_page"] = pending
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = PAGES[0]
    if "selected_location_code" not in st.session_state:
        st.session_state["selected_location_code"] = None
    if "include_simulated_data" not in st.session_state:
        st.session_state["include_simulated_data"] = True


def navigate_to(page: str, *, location_code: str | None = None) -> None:
    """Queue navigation to a valid section on the next rerun and optionally select a location."""
    if page in PAGES:
        st.session_state["pending_page"] = page
    if location_code is not None:
        st.session_state["selected_location_code"] = location_code


def render_sidebar(
    config: AppConfig,
    *,
    db_path: Path,
) -> tuple[str, bool]:
    """Render sidebar navigation, API readiness status, and sample-data controls."""
    init_navigation_state()

    with st.sidebar:
        st.markdown("## AeroTriage Odisha")
        st.caption(
            "Post-cyclone aerial building & road damage assessment and relief prioritisation prototype."
        )
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=list(PAGES),
            key="active_page",
        )

        st.divider()
        st.markdown("**AI Pipeline Configuration**")
        if config.has_gemini_api_key and config.has_gemini_model:
            st.success(f"Gemini ready (`{config.gemini_model}`)")
        elif config.has_gemini_api_key:
            st.warning("Gemini API key set, but `GEMINI_MODEL` is empty.")
        else:
            st.warning(
                "Gemini credentials not configured (`GEMINI_API_KEY` / `GEMINI_MODEL`). "
                "Dashboard, quality checks, mapping, and verification still operate."
            )

        if config.is_roboflow_enabled:
            st.info(f"Roboflow enabled (`{config.roboflow_model_id}`)")
        else:
            st.caption("Roboflow: Disabled (optional; unconfigured or unverified).")

        st.divider()
        st.markdown("**Demonstration Data Controls**")
        include_simulated = st.checkbox(
            "Include simulated Odisha demo locations",
            key="include_simulated_data",
        )
        if st.button(
            "Seed Simulated Odisha Sample Data",
            key="btn_seed_simulated_demo",
            width="stretch",
        ):
            summary = seed_simulated_sample_data(db_path=db_path, config=config)
            st.success(
                f"Simulated sample check complete: {summary.inserted_locations} location(s) added, "
                f"{summary.skipped_locations} existing skipped."
            )

        st.divider()
        st.caption(
            "MVP Scope: Building damage & road damage only. "
            "Relief priority scores are unvalidated prototype heuristics."
        )

    return str(selected_page), bool(include_simulated)
