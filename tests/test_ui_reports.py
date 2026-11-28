"""Streamlit AppTest tests for Location Comparison and Detailed Damage Reports."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from config import load_config
from data.sample_odisha import seed_simulated_sample_data
from db.database import (
    init_database,
    save_image_assessment,
    save_location,
)
from processing.image_ingestion import ingest_image
from schemas import (
    BoundingBoxDetection,
    BuildingDamageObservation,
    DamageDomain,
    DamageSeverityLevel,
    DataOrigin,
    ImageDamageAssessment,
    LocationRecord,
    RoadDamageObservation,
)
from scoring.relief_priority import score_location_and_persist

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _sharp_png_bytes() -> bytes:
    rng = np.random.default_rng(33)
    arr = rng.integers(30, 220, size=(640, 640, 3), dtype=np.uint8)
    for step in range(0, 640, 32):
        cv2.line(arr, (step, 0), (step, 639), (15, 15, 15), 2)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_comparison_table_and_detailed_report_before_after_and_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "ui_rep.db"
    monkeypatch.setenv("AEROTRIAGE_DB_PATH", str(db_file))
    monkeypatch.setenv("AEROTRIAGE_UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path)
    init_database(config=cfg)
    seed_simulated_sample_data(db_file)

    # Create an uploaded location WITH a verified before/after pair and real bounding box
    save_location(
        LocationRecord(
            location_code="ODI-REP-01",
            area_name="Report Test Cluster",
            district="Cuttack",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    before_ing = ingest_image(
        location_code="ODI-REP-01",
        raw_bytes=_sharp_png_bytes(),
        original_filename="before_ward.png",
        capture_phase="before",
        config=cfg,
        db_path=db_file,
    )
    after_ing = ingest_image(
        location_code="ODI-REP-01",
        raw_bytes=_sharp_png_bytes(),
        original_filename="after_ward.png",
        capture_phase="after",
        config=cfg,
        db_path=db_file,
    )
    save_image_assessment(
        ImageDamageAssessment(
            assessment_id="ass-rep-after",
            media_id=after_ing.media.media_id,
            location_code="ODI-REP-01",
            quality=after_ing.quality,
            building_damage=BuildingDamageObservation(
                observed=True,
                observation_status="observed",
                severity=DamageSeverityLevel.MAJOR,
                confidence=0.88,
                indicators=["roof_loss"],
                explanation="Roof damage on main block.",
            ),
            road_damage=RoadDamageObservation(
                observed=False,
                observation_status="not_observed",
                severity=DamageSeverityLevel.NONE,
                confidence=0.90,
                blocked_or_impassable=False,
                explanation="Access road clear.",
            ),
            detections=[
                BoundingBoxDetection(
                    detection_id="det-rep-1",
                    domain=DamageDomain.BUILDING,
                    label="damaged_roof",
                    confidence=0.88,
                    x_min=80.0,
                    y_min=80.0,
                    x_max=220.0,
                    y_max=220.0,
                    provider="roboflow",
                )
            ],
        ),
        db_file,
    )
    score_location_and_persist("ODI-REP-01", db_path=db_file, config=cfg)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    # 1. Location Comparison page includes insufficient-data Ganjam and uploaded ODI-REP-01
    at.sidebar.radio[0].set_value("Location Comparison").run()
    assert not at.exception
    df = at.dataframe[0].value
    assert "ODI-SIM-GANJ-04" in set(df["Area Code"])
    assert "ODI-REP-01" in set(df["Area Code"])

    # 2. Navigate to Damage Reports for ODI-REP-01 (has valid before/after + detection overlay)
    at.selectbox(key="cmp_open_report_select").set_value(
        "Report Test Cluster (ODI-REP-01) — UPLOADED"
    )
    at.button(key="cmp_open_report_btn").click().run()
    assert not at.exception
    assert any("Detailed Location Damage Report" in t.value for t in at.title)
    # Before/After pair + original + detection overlay should render images without error
    assert len(at.image) >= 4
    assert any("uncalibrated model estimate" in m.value for m in at.markdown)
    assert any("is_scientifically_validated=False" in w.value for w in at.warning)

    # 3. Switch to simulated location without real sample files on disk -> graceful notice & no before/after
    at.selectbox(key="detail_location_select").set_value("ODI-SIM-GANJ-04").run()
    assert not at.exception
    assert any(
        "No verified before-and-after image pair is available for this location." in i.value
        for i in at.info
    )
    assert any("no sample image file available on disk" in i.value for i in at.info)
