"""Odisha Overview dashboard page keeping uploaded and simulated data distinct."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import AppConfig
from schemas import DataOrigin
from ui.components import (
    render_priority_badge,
    render_provenance_badge,
    render_severity_badge,
    render_simulated_data_warning,
)
from ui.navigation import navigate_to
from ui.services import (
    ProvenanceMetrics,
    compute_provenance_metrics,
    load_location_summaries,
)


def _render_metrics_block(title: str, metrics: ProvenanceMetrics) -> None:
    st.subheader(title)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Assessed Locations", metrics.total_locations)
    c2.metric("Uploaded Media Assets", metrics.total_media)
    c3.metric("Locations Needing Review", metrics.locations_requiring_review)
    c4.metric(
        "High / Critical Priority (Prototype)",
        metrics.high_or_critical_priority_locations,
    )

    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("Analysable Images", metrics.analysable_images)
    q2.metric("Uncertain Images", metrics.uncertain_images)
    q3.metric("Unusable Images", metrics.unusable_images)
    q4.metric("Major Building Damage Locs", metrics.major_building_locations)
    q5.metric("Major Road Damage Locs", metrics.major_road_locations)


def render_dashboard_page(
    *,
    config: AppConfig,
    db_path: Path,
    include_simulated: bool,
) -> None:
    """Render the Odisha overview dashboard from actual SQLite records."""
    st.title("AeroTriage Odisha — Aerial Damage & Relief Prioritisation")
    st.caption(
        "Decision-support prototype focused strictly on post-cyclone building damage "
        "and road damage. Flood and agricultural damage are excluded from this MVP."
    )

    summaries = load_location_summaries(
        db_path=db_path, config=config, include_simulated=include_simulated
    )

    if not summaries:
        st.info(
            "No locations or assessments are stored in the database yet. "
            "Start by uploading aerial images or videos in **Feed Images for a Report**, "
            "or load the clearly labelled simulated Odisha demo dataset from the sidebar."
        )
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Go to Feed Images for a Report", key="dash_empty_upload"):
                navigate_to("Feed Images for a Report")
                st.rerun()
        return

    uploaded_rows = [r for r in summaries if r.location.origin == DataOrigin.UPLOADED]
    simulated_rows = [r for r in summaries if r.location.origin == DataOrigin.SIMULATED]

    if simulated_rows:
        render_simulated_data_warning(
            "Simulated metrics are shown separately below and are never combined into uploaded counts."
        )

    if uploaded_rows:
        uploaded_metrics = compute_provenance_metrics(summaries, DataOrigin.UPLOADED)
        _render_metrics_block("Uploaded Operational Records", uploaded_metrics)
    else:
        st.info(
            "No uploaded operational locations recorded yet. "
            "Use **Feed Images for a Report** to ingest real post-cyclone images or videos."
        )

    if simulated_rows:
        st.divider()
        sim_metrics = compute_provenance_metrics(summaries, DataOrigin.SIMULATED)
        _render_metrics_block("Simulated Odisha Demonstration Records (Demo Only)", sim_metrics)

    st.divider()
    st.subheader("Location Snapshot Summary")
    st.caption(
        "Damage severity (analysable imagery) and relief priority (unvalidated prototype heuristic) "
        "are displayed separately. Click a location's report button to inspect evidence."
    )

    for row in summaries:
        loc = row.location
        sev = row.report.severity
        pri = row.report.relief_priority

        with st.container(border=True):
            top_left, top_right = st.columns([3, 1])
            with top_left:
                st.markdown(
                    f"**{loc.area_name}** (`{loc.location_code}`) — District: {loc.district}  \n"
                    + render_provenance_badge(loc.origin),
                    unsafe_allow_html=True,
                )
            with top_right:
                if st.button(
                    "Open Report",
                    key=f"dash_open_{loc.location_code}",
                    width="stretch",
                ):
                    navigate_to("Damage Reports", location_code=loc.location_code)
                    st.rerun()

            b_col, r_col, p_col, rev_col = st.columns(4)
            with b_col:
                st.markdown(
                    "**Building Severity**  \n"
                    + render_severity_badge(score=sev.building_severity_score),
                    unsafe_allow_html=True,
                )
            with r_col:
                st.markdown(
                    "**Road Severity**  \n"
                    + render_severity_badge(score=sev.road_severity_score),
                    unsafe_allow_html=True,
                )
            with p_col:
                st.markdown(
                    "**Relief Priority (Heuristic)**  \n"
                    + render_priority_badge(pri.priority_score, pri.priority_tier),
                    unsafe_allow_html=True,
                )
            with rev_col:
                provisional_tag = (
                    " *(Provisional — unverified findings withheld)*"
                    if row.pending_review_count > 0
                    else ""
                )
                st.markdown(
                    f"**Media & Review**  \n"
                    f"{row.total_media_count} media | {row.human_review_status} "
                    f"(pending: {row.pending_review_count}){provisional_tag}"
                )
