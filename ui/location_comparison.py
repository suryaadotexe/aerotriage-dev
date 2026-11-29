"""Location Comparison page comparing latest snapshots across all assessed locations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from config import AppConfig
from schemas import DataOrigin
from ui.components import render_simulated_data_warning
from ui.navigation import navigate_to
from ui.services import LocationSummaryRow, load_location_summaries


def _format_score(value: float | None) -> str:
    if value is None:
        return "Not available"
    return f"{value:.1f}/100"


def _build_comparison_dataframe(rows: list[LocationSummaryRow]) -> pd.DataFrame:
    records = []
    for row in rows:
        loc = row.location
        sev = row.report.severity
        pri = row.report.relief_priority
        records.append(
            {
                "Area Code": loc.location_code,
                "Provenance": (
                    "SIMULATED" if loc.origin == DataOrigin.SIMULATED else "UPLOADED"
                ),
                "Severity": _format_score(sev.combined_damage_severity),
                "Priority Tier": pri.priority_tier.value.replace("_", " ").title(),
                "Review": row.human_review_status,
                "Priority Score": (
                    f"{pri.priority_score:.1f}/100"
                    if pri.priority_score is not None
                    else "Insufficient evidence"
                ),
                "Building Sev.": _format_score(sev.building_severity_score),
                "Road Sev.": _format_score(sev.road_severity_score),
                "Media": row.total_media_count,
                "Analysable": sev.analysable_image_count,
                "Uncertain": sev.uncertain_image_count,
                "Unusable": sev.unusable_image_count,
                "Area Name": loc.area_name,
                "District": loc.district,
                "_sort_priority": (
                    pri.priority_score if pri.priority_score is not None else -1.0
                ),
                "_sort_severity": (
                    sev.combined_damage_severity
                    if sev.combined_damage_severity is not None
                    else -1.0
                ),
            }
        )
    return pd.DataFrame(records)


def render_location_comparison_page(
    *,
    config: AppConfig,
    db_path: Path,
    include_simulated: bool,
) -> None:
    """Render sortable/filterable comparison table with click-through to detailed reports."""
    st.title("Location Assessment Comparison")
    st.caption(
        "Compares the latest scoring snapshot per location. Insufficient-evidence locations "
        "remain visible without fabricated rankings or zero substitution."
    )

    summaries = load_location_summaries(
        db_path=db_path, config=config, include_simulated=include_simulated
    )
    if not summaries:
        st.info("No locations found in the database.")
        return

    if any(r.location.origin == DataOrigin.SIMULATED for r in summaries):
        render_simulated_data_warning(
            "Simulated locations are clearly tagged 'SIMULATED' in the Provenance column."
        )

    f1, f2 = st.columns(2)
    prov_filter = f1.selectbox(
        "Filter by provenance",
        options=["All locations", "Uploaded only", "Simulated only"],
        key="cmp_prov_filter",
    )
    sort_by = f2.selectbox(
        "Sort order (insufficient-evidence locations stay last)",
        options=[
            "Prototype Priority Score (High to Low)",
            "Combined Damage Severity (High to Low)",
            "Area Code (A–Z)",
        ],
        key="cmp_sort_order",
    )

    filtered = summaries
    if prov_filter == "Uploaded only":
        filtered = [r for r in summaries if r.location.origin == DataOrigin.UPLOADED]
    elif prov_filter == "Simulated only":
        filtered = [r for r in summaries if r.location.origin == DataOrigin.SIMULATED]

    if not filtered:
        st.info("No locations match the selected filter.")
        return

    df = _build_comparison_dataframe(filtered)
    if sort_by == "Prototype Priority Score (High to Low)":
        df = df.sort_values(
            by=["_sort_priority", "Area Code"], ascending=[False, True]
        )
    elif sort_by == "Combined Damage Severity (High to Low)":
        df = df.sort_values(
            by=["_sort_severity", "Area Code"], ascending=[False, True]
        )
    else:
        df = df.sort_values(by=["Area Code"], ascending=[True])

    display_df = df.drop(columns=["_sort_priority", "_sort_severity"]).reset_index(
        drop=True
    )
    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Area Code": st.column_config.TextColumn("Area Code", width="small"),
            "Provenance": st.column_config.TextColumn("Provenance", width="small"),
            "Severity": st.column_config.TextColumn("Combined Sev.", width="small"),
            "Priority Tier": st.column_config.TextColumn("Priority Tier", width="small"),
            "Review": st.column_config.TextColumn("Review", width="small"),
            "Priority Score": st.column_config.TextColumn("Priority Score", width="small"),
            "Building Sev.": st.column_config.TextColumn("Building Sev.", width="small"),
            "Road Sev.": st.column_config.TextColumn("Road Sev.", width="small"),
        },
    )

    st.divider()
    st.subheader("Open Detailed Location Report")
    option_map = {
        f"{r.location.area_name} ({r.location.location_code}) — "
        f"{'SIMULATED' if r.location.origin == DataOrigin.SIMULATED else 'UPLOADED'}": r.location.location_code
        for r in filtered
    }
    chosen_label = st.selectbox(
        "Select a location to inspect its full damage report",
        options=list(option_map.keys()),
        key="cmp_open_report_select",
    )
    if st.button("Open Detailed Report", type="primary", key="cmp_open_report_btn"):
        navigate_to("Damage Reports", location_code=option_map[chosen_label])
        st.rerun()
