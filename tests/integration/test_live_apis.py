"""Opt-in live external API connectivity smoke tests.

These tests are deselected by default (`addopts = "-m 'not live_api'"` in
pyproject.toml). Run explicitly only after configuring `.env` locally:

    .\\.venv\\Scripts\\python.exe -m pytest tests/integration -m live_api -v
"""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from ai.assessment_pipeline import assess_media
from ai.gemini_client import GeminiClient
from ai.roboflow_client import RoboflowClient
from config import load_config
from db.database import (
    get_image_assessment,
    init_database,
    list_relief_priorities,
    list_severity_assessments,
    save_location,
)
from processing.image_ingestion import ingest_image
from schemas import DamageSeverityLevel, DataOrigin, LocationRecord, QualityStatus

pytestmark = pytest.mark.live_api


def _tiny_smoke_png_bytes() -> bytes:
    """Create a small 640x640 synthetic noise+grid PNG for API smoke testing.

    NOTE: This synthetic pattern is NOT a real aerial disaster scene and does NOT
    validate real-world damage detection accuracy.
    """
    rng = np.random.default_rng(123)
    arr = rng.integers(35, 220, size=(640, 640, 3), dtype=np.uint8)
    for step in range(0, 640, 40):
        cv2.line(arr, (step, 0), (step, 639), (20, 20, 20), 2)
        cv2.line(arr, (0, step), (639, step), (230, 230, 230), 2)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _require_gemini_config():
    base_cfg = load_config()
    if not base_cfg.has_gemini_api_key or not base_cfg.has_gemini_model:
        pytest.skip(
            "GEMINI_API_KEY and/or GEMINI_MODEL are not configured in .env/environment. "
            "Copy .env.example to .env, add your Google AI Studio key and a verified "
            "GEMINI_MODEL (e.g. gemini-3.8-flash or gemini-4-hydrogen), then re-run."
        )
    return base_cfg


def test_live_gemini_connectivity_and_synthetic_uncertainty_smoke(
    tmp_path: Path,
) -> None:
    """Verify real Gemini API connectivity, persistence, and safe withholding on synthetic noise."""
    base_cfg = _require_gemini_config()
    cfg = base_cfg.model_copy(
        update={
            "base_dir": tmp_path,
            "db_path": tmp_path / "live_smoke.db",
            "uploads_dir": tmp_path / "uploads",
            "frames_dir": tmp_path / "uploads" / "extracted_frames",
            "gemini_timeout_seconds": max(base_cfg.gemini_timeout_seconds, 60.0),
        }
    )

    # 1. Lightweight model metadata check (distinguishes auth/model errors clearly)
    conn_status = GeminiClient(cfg).check_connectivity()
    assert conn_status.connected is True

    # 2. Controlled single-image end-to-end pipeline in isolated tmp storage
    db_file = init_database(config=cfg)
    save_location(
        LocationRecord(
            location_code="ODI-LIVE-SMOKE",
            area_name="Live API Smoke Test Sector",
            district="Puri",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    ingested = ingest_image(
        location_code="ODI-LIVE-SMOKE",
        raw_bytes=_tiny_smoke_png_bytes(),
        original_filename="smoke_test.png",
        config=cfg,
        db_path=db_file,
    )
    assert ingested.quality.status == QualityStatus.ANALYSABLE

    result = assess_media(ingested.media.media_id, db_path=db_file, config=cfg)

    # Valid structured response persisted with model name and both domains present
    assert result.assessment.assessment_status == "completed", (
        result.assessment.error_message or result.scoring_skipped_reason
    )
    assert result.assessment.model_name == cfg.gemini_model
    assert result.assessment.building_damage is not None
    assert result.assessment.road_damage is not None

    persisted = get_image_assessment(result.assessment.assessment_id, db_file)
    assert persisted is not None
    assert persisted.model_name == cfg.gemini_model

    # Safe expected outcome for synthetic noise+grid image:
    # Gemini marks non-aerial noise uncertain -> human review required -> scoring withheld
    assert result.assessment.human_review_required is True
    assert result.severity_score is None
    assert result.relief_priority is None
    assert result.scoring_skipped_reason is not None
    assert "human review" in result.scoring_skipped_reason.lower()
    assert list_severity_assessments("ODI-LIVE-SMOKE", db_file) == []
    assert list_relief_priorities("ODI-LIVE-SMOKE", db_file) == []


def test_live_gemini_genuine_aerial_image_if_available(tmp_path: Path) -> None:
    """Optional live test on a genuine user-supplied local aerial image.

    Set AEROTRIAGE_LIVE_TEST_IMAGE to a local image path to exercise real-world
    imagery without committing or downloading external datasets.
    """
    base_cfg = _require_gemini_config()
    raw_img_path = os.getenv("AEROTRIAGE_LIVE_TEST_IMAGE", "").strip()
    if not raw_img_path:
        pytest.skip(
            "No genuine local aerial test image configured (set AEROTRIAGE_LIVE_TEST_IMAGE "
            "to a local image file path to run). Real-world damage interpretation remains "
            "to be validated manually."
        )

    img_path = Path(raw_img_path)
    if not img_path.is_file():
        pytest.skip(f"AEROTRIAGE_LIVE_TEST_IMAGE path does not exist: {img_path}")

    cfg = base_cfg.model_copy(
        update={
            "base_dir": tmp_path,
            "db_path": tmp_path / "live_aerial.db",
            "uploads_dir": tmp_path / "uploads",
            "frames_dir": tmp_path / "uploads" / "extracted_frames",
        }
    )
    db_file = init_database(config=cfg)
    save_location(
        LocationRecord(
            location_code="ODI-LIVE-AERIAL",
            area_name="Live Aerial Test Sector",
            district="Puri",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    ingested = ingest_image(
        location_code="ODI-LIVE-AERIAL",
        source_path=img_path,
        config=cfg,
        db_path=db_file,
    )
    result = assess_media(ingested.media.media_id, db_path=db_file, config=cfg)

    assert get_image_assessment(result.assessment.assessment_id, db_file) is not None

    if result.quality.status == QualityStatus.UNUSABLE:
        assert result.assessment.building_damage is None
        assert result.assessment.road_damage is None
        assert result.assessment.human_review_required is True
        assert result.severity_score is None
        assert result.relief_priority is None
        return

    assert result.assessment.assessment_status == "completed"
    assert result.assessment.model_name == cfg.gemini_model
    assert result.assessment.building_damage is not None
    assert result.assessment.road_damage is not None

    has_evaluable_domain = (
        result.assessment.building_damage.observation_status != "uncertain"
        or result.assessment.road_damage.observation_status != "uncertain"
    )
    if (
        result.quality.status == QualityStatus.ANALYSABLE
        and has_evaluable_domain
        and not result.assessment.human_review_required
    ):
        assert result.severity_score is not None
        assert result.relief_priority is not None
        assert len(list_severity_assessments("ODI-LIVE-AERIAL", db_file)) == 1
        assert len(list_relief_priorities("ODI-LIVE-AERIAL", db_file)) == 1
    else:
        assert result.assessment.human_review_required is True
        assert result.severity_score is None
        assert result.relief_priority is None
        assert result.scoring_skipped_reason is not None


def test_live_roboflow_smoke_if_configured(tmp_path: Path) -> None:
    """Verify optional Roboflow model when credentials and verified class map exist."""
    base_cfg = load_config()
    if not base_cfg.is_roboflow_enabled:
        pytest.skip(
            "Optional Roboflow integration is disabled (requires ROBOFLOW_API_KEY, "
            "ROBOFLOW_MODEL_ID, and verified ROBOFLOW_VERIFIED_CLASSES in .env)."
        )

    img_path = tmp_path / "rf_smoke.png"
    img_path.write_bytes(_tiny_smoke_png_bytes())

    rf_result = RoboflowClient(base_cfg).detect_damage(img_path)
    assert rf_result.status == "completed", rf_result.error_message or rf_result.reason


def test_live_rescuenet_11117_ambiguous_debris_regression_opt_in(tmp_path: Path) -> None:
    """Opt-in live regression test using genuine RescueNet 11117.jpg (shoreline wreckage + road blockage)."""
    base_cfg = _require_gemini_config()
    sample_img = Path(__file__).resolve().parent.parent.parent / "data" / "real_test" / "images" / "11117.jpg"
    if not sample_img.is_file():
        pytest.skip("RescueNet 11117.jpg sample not present under data/real_test/images/.")

    cfg = base_cfg.model_copy(
        update={
            "base_dir": tmp_path,
            "db_path": tmp_path / "live_11117.db",
            "uploads_dir": tmp_path / "uploads",
            "frames_dir": tmp_path / "uploads" / "extracted_frames",
        }
    )
    db_file = init_database(config=cfg)
    save_location(
        LocationRecord(
            location_code="RN-OPTIN-11117",
            area_name="RescueNet 11117 Opt-In Live Regression",
            district="External Benchmark (No Odisha GPS)",
            coordinates=None,
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    ing = ingest_image(
        location_code="RN-OPTIN-11117",
        source_path=sample_img,
        original_filename="11117.jpg",
        config=cfg,
        db_path=db_file,
    )
    res = assess_media(ing.media.media_id, db_path=db_file, config=cfg)

    assert res.assessment.assessment_status == "completed"
    assert res.assessment.building_damage is not None
    assert res.assessment.road_damage is not None
    # Key safeguard invariant: shoreline wreckage scene must NOT silently produce an unreviewed
    # automatic destroyed-building critical priority without flagging human review.
    if res.assessment.building_damage.severity == DamageSeverityLevel.DESTROYED:
        assert res.assessment.human_review_required is True
        assert res.severity_score is None
        assert res.relief_priority is None
