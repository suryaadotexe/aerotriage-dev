"""Streamlit entry point for AeroTriage Odisha."""

from __future__ import annotations

import streamlit as st

from config import load_config
from db.database import init_database
from ui.dashboard import render_dashboard_page
from ui.live_scan import render_live_scan_page
from ui.location_comparison import render_location_comparison_page
from ui.location_detail import render_location_detail_page
from ui.map_view import render_map_page
from ui.navigation import render_sidebar
from ui.styles import inject_custom_css
from ui.upload import render_upload_page
from ui.verification import render_verification_page


def main() -> None:
    """Configure Streamlit, initialize SQLite storage, and route active page."""
    st.set_page_config(
        page_title="AeroTriage Odisha",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    config = load_config()
    db_path = init_database(config=config)

    active_page, include_simulated = render_sidebar(config, db_path=db_path)

    if active_page == "Overview":
        render_dashboard_page(
            config=config, db_path=db_path, include_simulated=include_simulated
        )
    elif active_page == "Feed Images for a Report":
        render_upload_page(config=config, db_path=db_path)
    elif active_page == "Location Comparison":
        render_location_comparison_page(
            config=config, db_path=db_path, include_simulated=include_simulated
        )
    elif active_page == "Damage Reports":
        render_location_detail_page(
            config=config, db_path=db_path, include_simulated=include_simulated
        )
    elif active_page == "Human Verification Centre":
        render_verification_page(
            config=config, db_path=db_path, include_simulated=include_simulated
        )
    elif active_page == "Geographic Map":
        render_map_page(
            config=config, db_path=db_path, include_simulated=include_simulated
        )
    elif active_page == "Live Disaster Reports — Coming Soon":
        render_live_scan_page()


if __name__ == "__main__":
    main()
