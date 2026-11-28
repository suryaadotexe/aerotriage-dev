"""Streamlit AppTest integration tests for Geographic Map page."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from data.sample_odisha import seed_simulated_sample_data
from db.database import init_database

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_map_page_renders_with_simulated_warnings_and_excluded_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "ui_map.db"
    monkeypatch.setenv("AEROTRIAGE_DB_PATH", str(db_file))
    monkeypatch.setenv("AEROTRIAGE_UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    init_database(db_file)
    seed_simulated_sample_data(db_file)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Geographic Map").run()

    assert not at.exception
    assert any("Odisha Geographic Damage & Priority Map" in t.value for t in at.title)
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "SIMULATED DEMONSTRATION DATA PRESENT" in markdown_text
    # ODI-SIM-GANJ-04 has no coordinates -> listed in excluded section
    assert "ODI-SIM-GANJ-04" in markdown_text
    # Heatmap safeguard message visible (< 5 points)
    assert any("Severity density zone disabled" in c.value for c in at.caption)
    # External street view link button generated for plotted coordinate
    assert len(at.link_button) == 1
    assert "google.com/maps" in at.link_button[0].url


def test_map_component_failure_does_not_crash_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "ui_map_err.db"
    monkeypatch.setenv("AEROTRIAGE_DB_PATH", str(db_file))
    monkeypatch.setenv("AEROTRIAGE_UPLOADS_DIR", str(tmp_path / "uploads"))

    init_database(db_file)
    seed_simulated_sample_data(db_file)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("Simulated offline map component error")

    monkeypatch.setattr("ui.map_view.st_folium", _boom)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Geographic Map").run()

    assert not at.exception
    assert any("could not render" in w.value for w in at.warning)

    # Unrelated page still loads cleanly
    at.sidebar.radio[0].set_value("Overview").run()
    assert not at.exception
