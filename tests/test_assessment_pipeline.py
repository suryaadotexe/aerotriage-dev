"""End-to-end mocked tests for the quality-gated AI assessment pipeline."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from google.genai import errors as genai_errors
from PIL import Image

from ai.assessment_pipeline import assess_media, submit_human_verification
from ai.gemini_client import GeminiClient
from ai.roboflow_client import RoboflowClient
from config import load_config
from db.database import (
    get_image_assessment,
    init_database,
    list_assessments_for_location,
    list_human_verifications,
    list_relief_priorities,
    list_severity_assessments,
    save_location,
    save_media_record,
)
from processing.image_ingestion import ingest_image
from schemas import (
    DamageSeverityLevel,
    DataOrigin,
    LocationRecord,
    MediaRecord,
    QualityStatus,
    VerificationStatus,
)


def _sharp_image_bytes() -> bytes:
    rng = np.random.default_rng(21)
    arr = rng.integers(30, 220, size=(640, 640, 3), dtype=np.uint8)
    for step in range(0, 640, 32):
        cv2.line(arr, (step, 0), (step, 639), (15, 15, 15), 2)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _low_res_uncertain_bytes() -> bytes:
    rng = np.random.default_rng(22)
    arr = rng.integers(30, 220, size=(384, 384, 3), dtype=np.uint8)
    for step in range(0, 384, 24):
        cv2.line(arr, (step, 0), (step, 383), (15, 15, 15), 2)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _dark_unusable_bytes() -> bytes:
    arr = np.full((600, 600, 3), 4, dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


class _SpyGeminiSDK:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.call_count = 0
        self.models = self

    def generate_content(self, **kwargs):
        self.call_count += 1
        return self._handler(kwargs)


class _SpyRoboflowSDK:
    def __init__(self, payload=None, exc: Exception | None = None) -> None:
        self._payload = payload
        self._exc = exc
        self.call_count = 0

    def infer(self, image_path: str, model_id: str):
        self.call_count += 1
        if self._exc is not None:
            raise self._exc
        return self._payload


def _payload_json(
    *,
    bldg_observed: bool = True,
    bldg_status: str = "observed",
    bldg_sev: str = "major",
    road_observed: bool = True,
    road_status: str = "observed",
    road_sev: str = "moderate",
    road_blocked: bool = True,
    human_review: bool = False,
) -> str:
    return json.dumps(
        {
            "building_damage": {
                "observed": bldg_observed,
                "observation_status": bldg_status,
                "severity": bldg_sev,
                "confidence": 0.84,
                "affected_count_estimate": 4 if bldg_observed else 0,
                "indicators": ["roof_loss"] if bldg_observed else [],
                "explanation": "Roof damage observed." if bldg_observed else "No visible building damage.",
                "uncertainty_notes": "",
            },
            "road_damage": {
                "observed": road_observed,
                "observation_status": road_status,
                "severity": road_sev,
                "confidence": 0.79,
                "blocked_or_impassable": road_blocked,
                "indicators": ["fallen_trees"] if road_observed else [],
                "explanation": "Road obstructed." if road_observed else "No visible road damage.",
                "uncertainty_notes": "",
            },
            "overall_limitations": "Aerial nadir view only.",
            "human_review_recommended": human_review,
        }
    )


def _setup_location(tmp_path: Path, *, with_roboflow: bool = False):
    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path).model_copy(
        update={
            "gemini_api_key": "dummy-gemini-key",
            "gemini_model": "gemini-configured-id",
            **(
                {
                    "roboflow_api_key": "dummy-rf-key",
                    "roboflow_model_id": "odisha/damage/1",
                    "roboflow_verified_class_map": {
                        "damaged_roof": "building",
                        "blocked_road": "road",
                    },
                }
                if with_roboflow
                else {}
            ),
        }
    )
    db_file = init_database(config=cfg)
    save_location(
        LocationRecord(
            location_code="ODI-PIPE-01",
            area_name="Pipeline Test Sector",
            district="Puri",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    return cfg, db_file


def test_analysable_gemini_only_pipeline_persists_and_scores(tmp_path: Path) -> None:
    cfg, db_file = _setup_location(tmp_path, with_roboflow=False)
    ingested = ingest_image(
        location_code="ODI-PIPE-01",
        raw_bytes=_sharp_image_bytes(),
        original_filename="sector_a.png",
        config=cfg,
        db_path=db_file,
    )
    assert ingested.quality.status == QualityStatus.ANALYSABLE

    g_sdk = _SpyGeminiSDK(lambda _kw: SimpleNamespace(text=_payload_json()))
    res = assess_media(
        ingested.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=g_sdk),
    )

    assert g_sdk.call_count == 1
    assert res.roboflow_result is not None
    assert res.roboflow_result.status == "disabled"
    assert res.assessment.assessment_status == "completed"
    assert res.assessment.building_damage is not None
    assert res.assessment.road_damage is not None
    assert res.severity_score is not None
    assert res.severity_score.building_severity_score == 75.0
    assert res.severity_score.road_severity_score == 50.0
    assert res.relief_priority is not None
    assert res.relief_priority.priority_score is not None

    # Provenance & persisted record checks (no fake auto-created verification records)
    persisted = get_image_assessment(res.assessment.assessment_id, db_file)
    assert persisted is not None
    assert persisted.quality.preserved_original_path == ingested.media.preserved_original_path
    assert list_human_verifications(db_file, location_code="ODI-PIPE-01") == []


def test_unusable_and_missing_images_skip_ai_and_never_fabricate_damage(
    tmp_path: Path,
) -> None:
    cfg, db_file = _setup_location(tmp_path, with_roboflow=True)

    # 1. Dark unusable image
    dark_ingested = ingest_image(
        location_code="ODI-PIPE-01",
        raw_bytes=_dark_unusable_bytes(),
        original_filename="dark.png",
        config=cfg,
        db_path=db_file,
    )
    g_spy = _SpyGeminiSDK(lambda _kw: SimpleNamespace(text=_payload_json()))
    rf_spy = _SpyRoboflowSDK(payload={"predictions": []})

    res_dark = assess_media(
        dark_ingested.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=g_spy),
        roboflow_client=RoboflowClient(cfg, sdk_client=rf_spy),
    )
    assert g_spy.call_count == 0
    assert rf_spy.call_count == 0
    assert res_dark.assessment.quality.status == QualityStatus.UNUSABLE
    assert res_dark.assessment.building_damage is None
    assert res_dark.assessment.road_damage is None
    assert res_dark.assessment.human_review_required is True
    assert res_dark.assessment.assessment_skipped_reason is not None
    assert res_dark.severity_score is None
    assert res_dark.scoring_skipped_reason is not None

    # 2. Media record whose preserved file on disk was deleted/missing
    save_media_record(
        MediaRecord(
            media_id="med-missing-file",
            location_code="ODI-PIPE-01",
            original_filename="missing.png",
            preserved_original_path=str(tmp_path / "data" / "uploads" / "gone.png"),
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    res_missing = assess_media(
        "med-missing-file",
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=g_spy),
        roboflow_client=RoboflowClient(cfg, sdk_client=rf_spy),
    )
    assert g_spy.call_count == 0
    assert res_missing.assessment.quality.status == QualityStatus.UNUSABLE
    assert res_missing.assessment.building_damage is None
    assert res_missing.assessment.road_damage is None
    assert res_missing.assessment.human_review_required is True


def test_uncertain_image_marked_for_review_and_scoring_withheld(tmp_path: Path) -> None:
    cfg, db_file = _setup_location(tmp_path, with_roboflow=False)
    ingested = ingest_image(
        location_code="ODI-PIPE-01",
        raw_bytes=_low_res_uncertain_bytes(),
        original_filename="mid_res.png",
        config=cfg,
        db_path=db_file,
    )
    assert ingested.quality.status == QualityStatus.UNCERTAIN

    g_spy = _SpyGeminiSDK(lambda _kw: SimpleNamespace(text=_payload_json(human_review=True)))
    res = assess_media(
        ingested.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=g_spy),
    )
    assert res.assessment.human_review_required is True
    assert res.severity_score is None
    assert "human review" in (res.scoring_skipped_reason or "").lower()


def test_invalid_gemini_output_and_api_failures_recorded_without_zero_damage(
    tmp_path: Path,
) -> None:
    cfg, db_file = _setup_location(tmp_path)
    m1 = ingest_image(
        location_code="ODI-PIPE-01",
        raw_bytes=_sharp_image_bytes(),
        original_filename="img1.png",
        config=cfg,
        db_path=db_file,
    )
    m2 = ingest_image(
        location_code="ODI-PIPE-01",
        raw_bytes=_sharp_image_bytes(),
        original_filename="img2.png",
        config=cfg,
        db_path=db_file,
    )

    # 1. Invalid JSON from Gemini
    bad_json_res = assess_media(
        m1.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=_SpyGeminiSDK(lambda _kw: SimpleNamespace(text="not-json"))),
    )
    assert bad_json_res.assessment.assessment_status == "failed"
    assert bad_json_res.assessment.building_damage is None
    assert bad_json_res.assessment.road_damage is None
    assert bad_json_res.assessment.human_review_required is True
    assert bad_json_res.assessment.error_message is not None
    assert bad_json_res.severity_score is None

    # 2. Pipeline run without credentials (API failure path)
    no_creds_cfg = cfg.model_copy(update={"gemini_api_key": "", "gemini_model": ""})
    no_creds_res = assess_media(
        m2.media.media_id,
        db_path=db_file,
        config=no_creds_cfg,
    )
    assert no_creds_res.assessment.assessment_status == "failed"
    assert no_creds_res.assessment.building_damage is None
    assert "GEMINI_API_KEY" in (no_creds_res.assessment.error_message or "")
    assert list_severity_assessments("ODI-PIPE-01", db_file) == []


def test_gemini_roboflow_conflict_and_roboflow_failure_handling(tmp_path: Path) -> None:
    cfg, db_file = _setup_location(tmp_path, with_roboflow=True)
    m1 = ingest_image(
        location_code="ODI-PIPE-01",
        raw_bytes=_sharp_image_bytes(),
        original_filename="conflict.png",
        config=cfg,
        db_path=db_file,
    )
    m2 = ingest_image(
        location_code="ODI-PIPE-01",
        raw_bytes=_sharp_image_bytes(),
        original_filename="rf_fail.png",
        config=cfg,
        db_path=db_file,
    )

    # Conflict: Gemini says building not observed, Roboflow detects damaged_roof
    g_no_bldg = _SpyGeminiSDK(
        lambda _kw: SimpleNamespace(
            text=_payload_json(
                bldg_observed=False,
                bldg_status="not_observed",
                bldg_sev="none",
                road_observed=True,
                road_status="observed",
                road_sev="minor",
                road_blocked=False,
            )
        )
    )
    rf_bldg = _SpyRoboflowSDK(
        payload={
            "predictions": [
                {
                    "class": "damaged_roof",
                    "confidence": 0.90,
                    "x": 200.0,
                    "y": 200.0,
                    "width": 80.0,
                    "height": 80.0,
                }
            ]
        }
    )

    conflict_res = assess_media(
        m1.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=g_no_bldg),
        roboflow_client=RoboflowClient(cfg, sdk_client=rf_bldg),
    )
    assert conflict_res.assessment.has_model_conflict is True
    assert conflict_res.assessment.human_review_required is True
    assert len(conflict_res.assessment.detections) == 1
    assert conflict_res.assessment.building_damage is not None
    # Roboflow detection does NOT auto-overwrite Gemini semantic observation
    assert conflict_res.assessment.building_damage.observed is False

    # Roboflow failure does not block Gemini-only assessment
    g_valid = _SpyGeminiSDK(lambda _kw: SimpleNamespace(text=_payload_json()))
    rf_fail = _SpyRoboflowSDK(exc=genai_errors.ServerError(503, {"error": "down"}))
    rf_fail_res = assess_media(
        m2.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=g_valid),
        roboflow_client=RoboflowClient(cfg, sdk_client=rf_fail),
    )
    assert rf_fail_res.assessment.assessment_status == "completed"
    assert rf_fail_res.assessment.building_damage is not None
    assert rf_fail_res.roboflow_result is not None
    assert rf_fail_res.roboflow_result.status == "failed"
    assert rf_fail_res.severity_score is not None


def test_human_override_preserves_ai_and_appends_historical_scores(tmp_path: Path) -> None:
    cfg, db_file = _setup_location(tmp_path, with_roboflow=False)
    ingested = ingest_image(
        location_code="ODI-PIPE-01",
        raw_bytes=_sharp_image_bytes(),
        original_filename="review_target.png",
        config=cfg,
        db_path=db_file,
    )

    g_sdk = _SpyGeminiSDK(
        lambda _kw: SimpleNamespace(
            text=_payload_json(
                bldg_sev="minor",
                road_sev="minor",
                road_blocked=False,
            )
        )
    )
    run1 = assess_media(
        ingested.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=g_sdk),
    )
    assert run1.severity_score is not None
    assert run1.severity_score.building_severity_score == 25.0

    ver, scoring_res2 = submit_human_verification(
        assessment_id=run1.assessment.assessment_id,
        status=VerificationStatus.OVERRIDDEN,
        reviewer_name="District Engineer",
        building_severity_override=DamageSeverityLevel.DESTROYED,
        road_severity_override=DamageSeverityLevel.MAJOR,
        notes="Confirmed total roof collapse on raw upload.",
        db_path=db_file,
        config=cfg,
    )

    assert ver.status == VerificationStatus.OVERRIDDEN
    assert scoring_res2 is not None
    assert scoring_res2.severity.building_severity_score == 100.0
    assert scoring_res2.severity.road_severity_score == 75.0

    # Original AI assessment remains unchanged in SQLite
    stored_ai = get_image_assessment(run1.assessment.assessment_id, db_file)
    assert stored_ai is not None
    assert stored_ai.building_damage is not None
    assert stored_ai.building_damage.severity == DamageSeverityLevel.MINOR

    # Historical scoring snapshots are preserved (2 severity, 2 priority)
    assert len(list_assessments_for_location("ODI-PIPE-01", db_file)) == 1
    assert len(list_severity_assessments("ODI-PIPE-01", db_file)) == 2
    assert len(list_relief_priorities("ODI-PIPE-01", db_file)) == 2
