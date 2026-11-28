"""Mode 2 placeholder: Live Disaster Reports — Coming Soon (no fabricated feeds)."""

from __future__ import annotations

import streamlit as st


def render_live_scan_page() -> None:
    """Render an honest future-extension notice for Mode 2 without simulated live streams."""
    st.title("Live Disaster Reports — Coming Soon")
    st.info(
        "This planned future extension (Mode 2) is **not implemented** in the current MVP."
    )

    st.markdown(
        """
        ### Planned Future Capability
        In a post-hackathon phase, this module is intended to connect to an authenticated
        real-time image and video ingestion repository so verified incoming post-cyclone
        captures can enter the same quality-gated building and road assessment pipeline.

        ### Current MVP Status
        - **No live disaster feeds** are being scanned.
        - **No automatic drone telemetry or live streams** are connected.
        - **No fabricated live incidents or simulated real-time updates** are displayed here.

        To assess aerial images or video captures right now, use **Feed Images for a Report** (Mode 1).
        """
    )
