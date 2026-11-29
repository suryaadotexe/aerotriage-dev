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

    # Group into balanced 3-column tiers so labels never crush into 5-col slivers near 900px.
    s1, s2, s3 = st.columns(3)
    s1.metric("Assessed Locations", metrics.total_locations)
    s2.metric("Media Assets", metrics.total_media)
    s3.metric("Needs Review", metrics.locations_requiring_review)

    q1, q2, q3 = st.columns(3)
    q1.metric("Analysable", metrics.analysable_images)
    q2.metric("Uncertain", metrics.uncertain_images)
    q3.metric("Unusable", metrics.unusable_images)

    d1, d2, d3 = st.columns(3)
    d1.metric("Major Buildings", metrics.major_building_locations)
    d2.metric("Major Roads", metrics.major_road_locations)
    d3.metric("High / Critical", metrics.high_or_critical_priority_locations)
    st.caption(
        "Major damage counts locations with severity >= 75/100; High / Critical reflects prototype heuristic priority >= 50/100 (unvalidated)."
    )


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
            st.markdown(
                f"**{loc.area_name}** (`{loc.location_code}`) — District: {loc.district}  \n"
                + render_provenance_badge(loc.origin),
                unsafe_allow_html=True,
            )

            # Use 2x2 paired blocks so badges never wrap mid-word or clip near 900px.
            b_col, r_col = st.columns(2)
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

            p_col, rev_col = st.columns(2)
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

            if st.button(
                "Open Report",
                key=f"dash_open_{loc.location_code}",
            ):
                navigate_to("Damage Reports", location_code=loc.location_code)
                st.rerun()
