"""Geographic Map page integrating Folium map builder and non-map location summaries."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from streamlit_folium import st_folium

from config import AppConfig
from mapping.map_builder import build_odisha_map
from mapping.map_data import prepare_map_dataset
from schemas import DataOrigin
from ui.components import render_simulated_data_warning
from ui.navigation import navigate_to


def render_map_page(
    *,
    config: AppConfig,
    db_path: Path,
    include_simulated: bool,
) -> None:
    """Render the interactive Odisha Folium map, street-view links, and excluded list."""
    st.title("Odisha Geographic Damage & Priority Map")
    st.caption(
        "Geographic presentation layer using validated coordinates only. "
        "Damage severity and unvalidated prototype relief priority are separated into distinct layers."
    )

    dataset = prepare_map_dataset(
        db_path=db_path, config=config, include_simulated=include_simulated
    )

    if dataset.contains_simulated_data:
        render_simulated_data_warning(
            "Simulated locations are plotted in a separate demo layer and never represent real incidents."
        )

    map_result = build_odisha_map(dataset, map_config=config.map_config)

    for warn in map_result.warnings:
        st.caption(f"Map notice: {warn}")

    try:
        st_folium(
            map_result.folium_map,
            height=540,
            use_container_width=True,
            key="odisha_folium_map",
            returned_objects=[],
        )
    except Exception as exc:
        st.warning(
            f"Interactive map widget could not render in this viewer ({exc}). "
            "Location summaries and external street-view links remain accessible below."
        )

    st.caption(
        "Tile source: OpenStreetMap (`© OpenStreetMap contributors`) or configured `AEROTRIAGE_MAP_TILE_URL`. "
        "If external map tiles are unreachable offline, markers and legend remain usable over a neutral canvas."
    )

    # Open detailed report selector
    all_points = [*dataset.plotted_points, *dataset.excluded_locations]
    if all_points:
        st.subheader("Inspect Location Report or External Street-Level View")
        loc_map = {
            f"{pt.area_name} ({pt.location_code}) — "
            f"{'SIMULATED' if pt.origin == DataOrigin.SIMULATED else 'UPLOADED'}": pt
            for pt in all_points
        }
        chosen_lbl = st.selectbox(
            "Select a location",
            options=list(loc_map.keys()),
            key="map_select_location",
        )
        chosen_pt = loc_map[chosen_lbl]
        c1, c2 = st.columns([1, 2])
        with c1:
            if st.button(
                "Open Detailed Report",
                type="primary",
                key="map_open_report_btn",
            ):
                navigate_to("Damage Reports", location_code=chosen_pt.location_code)
                st.rerun()
        with c2:
            if chosen_pt.street_view.available and chosen_pt.street_view.url:
                st.link_button(
                    "Open External Street-Level View (Google Maps)",
                    url=chosen_pt.street_view.url,
                )
                st.caption(chosen_pt.street_view.disclaimer)
            else:
                st.caption(
                    f"Street-level view unavailable: {chosen_pt.street_view.unavailable_reason}"
                )

    if dataset.excluded_locations:
        st.divider()
        st.subheader("Locations Excluded from Map (Missing or Invalid Coordinates)")
        st.caption(
            "Coordinates are never inferred from area names or randomly generated; "
            "these locations remain accessible here and in Location Comparison / Damage Reports."
        )
        for ex in dataset.excluded_locations:
            with st.container(border=True):
                st.markdown(
                    f"**{ex.area_name}** (`{ex.location_code}`) — District: {ex.district} "
                    f"({'SIMULATED DEMO' if ex.origin == DataOrigin.SIMULATED else 'UPLOADED'})"
                )
                st.caption(ex.exclusion_reason or "Coordinates unavailable.")
