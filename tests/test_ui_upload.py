"""Tests for Mode 1 upload workflow, validation, rerun safety, and mocked AI."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from ai.gemini_client import GeminiClient
from config import VideoProcessingConfig, load_config
from data.sample_odisha import SIMULATED_LOCATIONS, seed_simulated_sample_data
from db.database import (
    init_database,
    list_assessments_for_location,
    list_locations,
    list_media_for_location,
    save_location,
)
from schemas import DataOrigin, LocationRecord
from ui.services import (
    compute_upload_batch_signature,
    process_uploaded_files_for_location,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _sharp_png_bytes() -> bytes:
    rng = np.random.default_rng(77)
    arr = rng.integers(30, 220, size=(640, 640, 3), dtype=np.uint8)
    for step in range(0, 640, 32):
        cv2.line(arr, (step, 0), (step, 639), (15, 15, 15), 2)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _dark_png_bytes() -> bytes:
    arr = np.full((600, 600, 3), 4, dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _synthetic_avi_bytes(tmp_path: Path) -> bytes | None:
    vid_path = tmp_path / "synth.avi"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (640, 640)
    )
    if not writer.isOpened():
        writer.release()
        return None
    rng = np.random.default_rng(88)
    try:
        for idx in range(10):
            frame = rng.integers(30, 220, size=(640, 640, 3), dtype=np.uint8)
            cv2.line(frame, (0, idx * 40), (639, idx * 40), (15, 15, 15), 3)
            writer.write(frame)
    finally:
        writer.release()
    return vid_path.read_bytes() if vid_path.exists() else None


class _FakeGeminiSDK:
    def __init__(self, text: str) -> None:
        self._text = text
        self.calls = 0
        self.models = self

    def generate_content(self, **_kwargs):
        self.calls += 1
        return SimpleNamespace(text=self._text)


def _valid_gemini_json() -> str:
    return json.dumps(
        {
            "building_damage": {
                "observed": True,
                "observation_status": "observed",
                "severity": "major",
                "confidence": 0.85,
                "affected_count_estimate": 3,
                "indicators": ["missing_roof_sheeting"],
                "explanation": "Roof loss visible.",
                "uncertainty_notes": "",
            },
            "road_damage": {
                "observed": True,
                "observation_status": "observed",
                "severity": "moderate",
                "confidence": 0.80,
                "blocked_or_impassable": True,
                "indicators": ["fallen_trees"],
                "explanation": "Debris blocking road.",
                "uncertainty_notes": "",
            },
            "overall_limitations": "Nadir aerial frame.",
            "human_review_recommended": False,
        }
    )


def test_upload_page_location_creation_and_simulated_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "ui_upload.db"
    monkeypatch.setenv("AEROTRIAGE_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("AEROTRIAGE_DB_PATH", str(db_file))
    monkeypatch.setenv("AEROTRIAGE_UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GEMINI_MODEL", "")

    init_database(db_file)
    seed_simulated_sample_data(db_file)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Feed Images for a Report").run()
    assert not at.exception
    assert any("Gemini API credentials" in w.value for w in at.warning)

    # Attempting to create a location colliding with a simulated code is blocked
    sim_code = SIMULATED_LOCATIONS[0].location_code
    at.text_input[0].set_value(sim_code)
    at.text_input[1].set_value("Colliding Area")
    at.text_input[2].set_value("Puri")
    at.button[0].click().run()
    assert any("simulated demo record" in e.value.lower() for e in at.error)

    # Valid new uploaded location succeeds
    at.text_input[0].set_value("ODI-UPL-NEW-01")
    at.text_input[1].set_value("New Puri Ward")
    at.text_input[2].set_value("Puri")
    at.button[0].click().run()
    assert not at.exception
    assert any("Created uploaded location" in s.value for s in at.success)
    created = [l for l in list_locations(db_file) if l.location_code == "ODI-UPL-NEW-01"]
    assert len(created) == 1
    assert created[0].origin == DataOrigin.UPLOADED

    # Ordinary Streamlit rerun must not duplicate records or assessments
    at.run()
    assert list_assessments_for_location("ODI-UPL-NEW-01", db_file) == []


def test_upload_batch_images_unusable_invalid_and_missing_credentials(
    tmp_path: Path,
) -> None:
    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path).model_copy(
        update={
            "gemini_api_key": "dummy-key",
            "gemini_model": "gemini-test-model",
            "video": VideoProcessingConfig(sampling_interval_seconds=1.0, max_extracted_frames=2),
        }
    )
    db_file = init_database(config=cfg)
    save_location(
        LocationRecord(
            location_code="ODI-UPL-BATCH",
            area_name="Batch Ward",
            district="Kendrapara",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )

    fake_sdk = _FakeGeminiSDK(_valid_gemini_json())
    g_client = GeminiClient(cfg, sdk_client=fake_sdk)

    files: list[tuple[str, bytes]] = [
        ("clear_1.png", _sharp_png_bytes()),
        ("dark_unusable.png", _dark_png_bytes()),
        ("corrupt.jpg", b"not-a-valid-image"),
    ]
    vid_bytes = _synthetic_avi_bytes(tmp_path)
    if vid_bytes is not None:
        files.append(("pass.avi", vid_bytes))

    statuses = process_uploaded_files_for_location(
        location_code="ODI-UPL-BATCH",
        uploaded_files=files,
        config=cfg,
        db_path=db_file,
        gemini_client=g_client,
        temp_dir=tmp_path,
    )

    labels = [s.status_label for s in statuses]
    assert "Assessment completed" in labels
    assert "Unusable — assessment skipped" in labels
    assert "Ingestion failed" in labels
    if vid_bytes is not None:
        assert "Frames extracted" in labels
        assert fake_sdk.calls == 3  # 1 clear image + 2 sampled video frames; dark skipped
    else:
        assert fake_sdk.calls == 1

    # Batch signature determinism for rerun guard
    sig1 = compute_upload_batch_signature("ODI-UPL-BATCH", files)
    sig2 = compute_upload_batch_signature("ODI-UPL-BATCH", files)
    assert sig1 == sig2

    # Without credentials, AI fails safely without zero-damage fabrication
    no_cred_cfg = cfg.model_copy(update={"gemini_api_key": "", "gemini_model": ""})
    no_cred_statuses = process_uploaded_files_for_location(
        location_code="ODI-UPL-BATCH",
        uploaded_files=[("clear_2.png", _sharp_png_bytes())],
        config=no_cred_cfg,
        db_path=db_file,
        temp_dir=tmp_path,
    )
    assert no_cred_statuses[0].status_label == "Assessment failed"
    assert no_cred_statuses[0].is_error is True
    assert len(list_media_for_location("ODI-UPL-BATCH", db_file)) >= 3

    # Unusable image (dark_unusable.png) must NOT have duplicate skipped_unusable assessments
    unusable_media = [
        m for m in list_media_for_location("ODI-UPL-BATCH", db_file)
        if m.original_filename == "dark_unusable.png"
    ]
    assert len(unusable_media) == 1
    unusable_asses = [
        a for a in list_assessments_for_location("ODI-UPL-BATCH", db_file)
        if a.media_id == unusable_media[0].media_id
    ]
    assert len(unusable_asses) == 1


def test_upload_page_interactive_gps_checkbox_enables_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "ui_gps.db"
    monkeypatch.setenv("AEROTRIAGE_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("AEROTRIAGE_DB_PATH", str(db_file))
    monkeypatch.setenv("AEROTRIAGE_UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GEMINI_MODEL", "")
    init_database(db_file)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio(key="active_page").set_value("Feed Images for a Report").run()
    assert not at.exception

    gps_checkbox = at.checkbox(key="upload_include_coords")
    assert gps_checkbox.value is False
    gps_checkbox.set_value(True).run()

    at.text_input[0].set_value("ODI-UPL-GPS-01")
    at.text_input[1].set_value("Chilika Ward 2")
    at.text_input[2].set_value("Puri")
    at.number_input[0].set_value(19.725)
    at.number_input[1].set_value(85.315)
    at.button[0].click().run()
    assert not at.exception
    assert any("Created uploaded location" in s.value for s in at.success)

    saved = [l for l in list_locations(db_file) if l.location_code == "ODI-UPL-GPS-01"]
    assert len(saved) == 1
    assert saved[0].coordinates is not None
    assert saved[0].coordinates.source == "user_supplied"
    assert saved[0].coordinates.latitude == pytest.approx(19.725)
    assert saved[0].coordinates.longitude == pytest.approx(85.315)
