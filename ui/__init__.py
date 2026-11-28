"""Streamlit UI package for AeroTriage Odisha."""

from ui.dashboard import render_dashboard_page
from ui.live_scan import render_live_scan_page
from ui.location_comparison import render_location_comparison_page
from ui.location_detail import render_location_detail_page
from ui.map_view import render_map_page
from ui.navigation import PAGES, navigate_to, render_sidebar
from ui.upload import render_upload_page
from ui.verification import render_verification_page

__all__ = [
    "PAGES",
    "navigate_to",
    "render_dashboard_page",
    "render_live_scan_page",
    "render_location_comparison_page",
    "render_location_detail_page",
    "render_map_page",
    "render_sidebar",
    "render_upload_page",
    "render_verification_page",
]
