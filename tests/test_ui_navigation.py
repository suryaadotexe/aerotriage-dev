"""Streamlit AppTest integration tests for app startup, navigation, and empty states."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ui.navigation import PAGES

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _configure_isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEROTRIAGE_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("AEROTRIAGE_DB_PATH", str(tmp_path / "ui_nav.db"))
    monkeypatch.setenv("AEROTRIAGE_UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("AEROTRIAGE_FRAMES_DIR", str(tmp_path / "uploads" / "frames"))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GEMINI_MODEL", "")
    monkeypatch.setenv("ROBOFLOW_API_KEY", "")
    monkeypatch.setenv("ROBOFLOW_MODEL_ID", "")
    monkeypatch.setenv("ROBOFLOW_VERIFIED_CLASSES", "")


def test_app_starts_without_credentials_and_shows_empty_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_isolated_env(tmp_path, monkeypatch)
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    assert any("AeroTriage Odisha" in t.value for t in at.title)
    assert any("No locations or assessments" in i.value for i in at.info)
    assert any("Gemini credentials not configured" in w.value for w in at.sidebar.warning)


def test_all_seven_navigation_pages_load_without_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_isolated_env(tmp_path, monkeypatch)
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    nav_radio = at.sidebar.radio[0]
    assert tuple(nav_radio.options) == PAGES

    for page_name in PAGES:
        nav_radio.set_value(page_name).run()
        assert not at.exception, f"Exception on page '{page_name}': {at.exception}"

    # Verify Live Disaster Reports page states clearly it is not implemented
    assert any("Live Disaster Reports" in t.value for t in at.title)
    assert any("not implemented" in i.value.lower() for i in at.info)
