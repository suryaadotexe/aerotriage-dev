"""Streamlit AppTest tests for Human Verification Centre."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from config import load_config
from db.database import (
    get_image_assessment,
    init_database,
    list_human_verifications,
    list_severity_assessments,
    save_image_assessment,
    save_location,
)
from processing.image_ingestion import ingest_image
from schemas import (
    BuildingDamageObservation,
    DamageSeverityLevel,
    DataOrigin,
    ImageDamageAssessment,
    LocationRecord,
    RoadDamageObservation,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _sharp_png_bytes() -> bytes:
    rng = np.random.default_rng(55)
    arr = rng.integers(30, 220, size=(640, 640, 3), dtype=np.uint8)
    for step in range(0, 640, 32):
        cv2.line(arr, (step, 0), (step, 639), (15, 15, 15), 2)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_verification_centre_requires_reviewer_persists_override_and_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "ui_ver.db"
    uploads = tmp_path / "uploads"
    monkeypatch.setenv("AEROTRIAGE_DB_PATH", str(db_file))
    monkeypatch.setenv("AEROTRIAGE_UPLOADS_DIR", str(uploads))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path)
    init_database(config=cfg)
    save_location(
        LocationRecord(
            location_code="ODI-VER-01",
            area_name="Verification Ward",
            district="Balasore",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    ingested = ingest_image(
        location_code="ODI-VER-01",
        raw_bytes=_sharp_png_bytes(),
        original_filename="verify_me.png",
        config=cfg,
        db_path=db_file,
    )
    save_image_assessment(
        ImageDamageAssessment(
            assessment_id="ass-ver-01",
            media_id=ingested.media.media_id,
            location_code="ODI-VER-01",
            quality=ingested.quality,
            building_damage=BuildingDamageObservation(
                observed=True,
                observation_status="observed",
                severity=DamageSeverityLevel.MINOR,
                confidence=0.60,
                explanation="Initial AI estimate: minor damage.",
            ),
            road_damage=RoadDamageObservation(
                observed=False,
                observation_status="not_observed",
                severity=DamageSeverityLevel.NONE,
                confidence=0.70,
                blocked_or_impassable=False,
                explanation="Road clear.",
            ),
            has_model_conflict=True,
            human_review_required=True,
            evidence_summary="Model conflict flagged for test.",
        ),
        db_file,
    )

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Human Verification Centre").run()
    assert not at.exception
    assert any("verify_me.png" in m.value for m in at.markdown)

    # Empty reviewer name must be rejected
    at.button(key="FormSubmitter:ver_form_ass-ver-01-Submit Verification Decision").click().run()
    assert any("Explicit reviewer name is required" in e.value for e in at.error)
    assert list_human_verifications(db_file) == []

    # Valid override submission persists verification + historical score while preserving AI finding
    at.text_input(key="ver_reviewer_ass-ver-01").set_value("Odisha Senior Analyst")
    at.selectbox(key="ver_decision_ass-ver-01").set_value("overridden")
    at.selectbox(key="ver_b_ovr_ass-ver-01").set_value("destroyed")
    at.text_area(key="ver_notes_ass-ver-01").set_value("Confirmed total roof collapse.")
    at.button(key="FormSubmitter:ver_form_ass-ver-01-Submit Verification Decision").click().run()

    assert not at.exception
    assert any("Saved verification" in s.value for s in at.success)

    vers = list_human_verifications(db_file, location_code="ODI-VER-01")
    assert len(vers) == 1
    assert vers[0].reviewer_name == "Odisha Senior Analyst"
    assert vers[0].building_severity_override == DamageSeverityLevel.DESTROYED
    assert vers[0].original_image_path == ingested.media.preserved_original_path

    # Original AI finding remains intact
    stored_ai = get_image_assessment("ass-ver-01", db_file)
    assert stored_ai is not None and stored_ai.building_damage is not None
    assert stored_ai.building_damage.severity == DamageSeverityLevel.MINOR

    # Historical severity snapshot updated using override (building=100.0)
    sevs = list_severity_assessments("ODI-VER-01", db_file)
    assert len(sevs) == 1
    assert sevs[0].building_severity_score == 100.0
