"""Streamlit AppTest integration tests for Overview dashboard and provenance separation."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from data.sample_odisha import seed_simulated_sample_data
from db.database import init_database, save_location
from schemas import DataOrigin, LocationRecord

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_dashboard_separates_uploaded_and_simulated_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "ui_dash.db"
    monkeypatch.setenv("AEROTRIAGE_DB_PATH", str(db_file))
    monkeypatch.setenv("AEROTRIAGE_UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    init_database(db_file)
    seed_simulated_sample_data(db_file)
    save_location(
        LocationRecord(
            location_code="ODI-REAL-01",
            area_name="Uploaded Ward Alpha",
            district="Puri",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    subheader_texts = [s.value for s in at.subheader]
    assert "Uploaded Operational Records" in subheader_texts
    assert "Simulated Odisha Demonstration Records (Demo Only)" in subheader_texts

    # Verify simulated warning banner rendered
    markdown_html = "\n".join(m.value for m in at.markdown)
    assert "SIMULATED DEMONSTRATION DATA PRESENT" in markdown_html

    # Toggle off simulated data via sidebar checkbox -> simulated block disappears
    sim_checkbox = at.sidebar.checkbox[0]
    sim_checkbox.set_value(False).run()
    assert not at.exception
    assert "Simulated Odisha Demonstration Records (Demo Only)" not in [
        s.value for s in at.subheader
    ]
