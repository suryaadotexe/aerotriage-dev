"""Offline deterministic regression tests for false-positive reduction, review triggers,
provisional scoring safeguards, human verification history, and DB backward compatibility.
"""

from __future__ import annotations

import json
import sqlite3
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from ai.assessment_pipeline import assess_media, submit_human_verification
from ai.gemini_client import GeminiClient
from config import load_config
from db.database import (
    get_image_assessment,
    get_location_report,
    init_database,
    list_human_verifications,
    list_severity_assessments,
    save_location,
)
from processing.image_ingestion import ingest_image
from schemas import (
    DamageSeverityLevel,
    DataOrigin,
    LocationRecord,
    QualityStatus,
    ReliefPriorityTier,
    VerificationStatus,
)
from scoring.relief_priority import calculate_relief_priority, score_location_and_persist

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class _MockSDK:
    def __init__(self, payload: dict) -> None:
        self._payload = json.dumps(payload)
        self.models = self

    def generate_content(self, **_kwargs):
        return SimpleNamespace(text=self._payload)


def _sharp_png_bytes() -> bytes:
    rng = np.random.default_rng(101)
    arr = rng.integers(30, 220, size=(640, 640, 3), dtype=np.uint8)
    for step in range(0, 640, 32):
        cv2.line(arr, (step, 0), (step, 639), (15, 15, 15), 2)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _blurry_png_bytes() -> bytes:
    arr = _sharp_png_bytes()
    with Image.open(BytesIO(arr)) as im:
        np_arr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    blurred = cv2.GaussianBlur(np_arr, (45, 45), 18.0)
    ok, enc = cv2.imencode(".png", blurred)
    assert ok
    return enc.tobytes()


def _setup(tmp_path: Path, loc_code: str = "ODI-REG-01"):
    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path).model_copy(
        update={"gemini_api_key": "dummy-key", "gemini_model": "gemini-3.5-flash"}
    )
    db_file = init_database(config=cfg)
    save_location(
        LocationRecord(
            location_code=loc_code,
            area_name="Regression Ward",
            district="Puri",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    return cfg, db_file


def test_genuine_destroyed_building_with_structural_evidence_still_scored(tmp_path: Path) -> None:
    cfg, db_file = _setup(tmp_path)
    ing = ingest_image(
        location_code="ODI-REG-01",
        raw_bytes=_sharp_png_bytes(),
        original_filename="10838_like.png",
        config=cfg,
        db_path=db_file,
    )
    payload = {
        "building_damage": {
            "observed": True,
            "observation_status": "observed",
            "severity": "destroyed",
            "confidence": 0.94,
            "affected_count_estimate": 4,
            "indicators": ["scoured_concrete_foundations", "exposed_roof_framing", "missing_roof_sheeting"],
            "explanation": "Concrete foundation slabs and exposed roof framing visible across four residential footprints.",
            "uncertainty_notes": "Exact count estimated from visible concrete foundation pads.",
        },
        "road_damage": {
            "observed": False,
            "observation_status": "not_observed",
            "severity": "none",
            "confidence": 0.85,
            "blocked_or_impassable": False,
            "indicators": [],
            "explanation": "Paved street alongside properties remains unobstructed.",
            "uncertainty_notes": "",
        },
        "overall_limitations": "Nadir aerial perspective only.",
        "human_review_recommended": False,
    }
    res = assess_media(
        ing.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=_MockSDK(payload)),
    )
    assert res.assessment.human_review_required is False
    assert res.severity_score is not None
    assert res.severity_score.building_severity_score == 100.0
    assert res.relief_priority is not None
    assert res.relief_priority.priority_score is not None


def test_loose_shoreline_debris_and_high_confidence_still_trigger_review_and_withhold_critical_priority(
    tmp_path: Path,
) -> None:
    cfg, db_file = _setup(tmp_path)
    m1 = ingest_image(
        location_code="ODI-REG-01",
        raw_bytes=_sharp_png_bytes(),
        original_filename="11117_like_ambiguous.png",
        config=cfg,
        db_path=db_file,
    )
    # High confidence (0.98) + human_review_recommended=False must NOT bypass triggers
    ambiguous_payload = {
        "building_damage": {
            "observed": True,
            "observation_status": "observed",
            "severity": "destroyed",
            "confidence": 0.98,
            "affected_count_estimate": 5,
            "indicators": ["total_structural_collapse", "structural_debris_field"],
            "explanation": "Timber and metal wreckage along the shoreline appears flattened into debris fields.",
            "uncertainty_notes": "Exact count of pre-existing individual structures is difficult to determine due to severe structural disaggregation.",
        },
        "road_damage": {
            "observed": True,
            "observation_status": "observed",
            "severity": "major",
            "confidence": 0.92,
            "blocked_or_impassable": True,
            "indicators": ["debris_on_roadway", "fallen_trees_across_road"],
            "explanation": "Access roadway on right side is obstructed by heavy debris piles.",
            "uncertainty_notes": "",
        },
        "overall_limitations": "Extensive debris scatter obscures precise ground features and building footprints.",
        "human_review_recommended": False,
    }
    res = assess_media(
        m1.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=_MockSDK(ambiguous_payload)),
    )
    assert res.assessment.human_review_required is True
    assert len(res.assessment.human_review_reasons) >= 2
    assert res.severity_score is None
    assert res.relief_priority is None
    assert "human review" in (res.scoring_skipped_reason or "").lower()

    # Even invoking priority scoring directly must withhold automatic critical priority while review is pending
    direct_pri = calculate_relief_priority("ODI-REG-01", [res.assessment])
    assert direct_pri.priority_score is None
    assert direct_pri.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA


def test_pure_debris_without_structural_anchors_triggers_review(tmp_path: Path) -> None:
    cfg, db_file = _setup(tmp_path)
    ing = ingest_image(
        location_code="ODI-REG-01",
        raw_bytes=_sharp_png_bytes(),
        original_filename="debris_only.png",
        config=cfg,
        db_path=db_file,
    )
    debris_only_payload = {
        "building_damage": {
            "observed": True,
            "observation_status": "observed",
            "severity": "major",
            "confidence": 0.96,
            "affected_count_estimate": None,
            "indicators": ["scattered_wreckage", "shoreline_debris_pile"],
            "explanation": "Dense scattered wreckage and flotsam concentrated along the bank.",
            "uncertainty_notes": "",
        },
        "road_damage": {
            "observed": False,
            "observation_status": "not_observed",
            "severity": "none",
            "confidence": 0.88,
            "blocked_or_impassable": False,
            "indicators": [],
            "explanation": "No roadway blockage visible.",
            "uncertainty_notes": "",
        },
        "overall_limitations": "Nadir capture.",
        "human_review_recommended": False,
    }
    res = assess_media(
        ing.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=_MockSDK(debris_only_payload)),
    )
    assert res.assessment.human_review_required is True
    assert any("without clear identifiable structural features" in r for r in res.assessment.human_review_reasons)
    assert res.severity_score is None


def test_road_blockage_only_without_inventing_building_damage(tmp_path: Path) -> None:
    cfg, db_file = _setup(tmp_path)
    ing = ingest_image(
        location_code="ODI-REG-01",
        raw_bytes=_sharp_png_bytes(),
        original_filename="road_only.png",
        config=cfg,
        db_path=db_file,
    )
    payload = {
        "building_damage": {
            "observed": False,
            "observation_status": "not_observed",
            "severity": "none",
            "confidence": 0.91,
            "affected_count_estimate": 0,
            "indicators": [],
            "explanation": "No identifiable building structures present in the scene.",
            "uncertainty_notes": "",
        },
        "road_damage": {
            "observed": True,
            "observation_status": "observed",
            "severity": "major",
            "confidence": 0.9,
            "blocked_or_impassable": True,
            "indicators": ["fallen_trees_across_road", "debris_on_roadway"],
            "explanation": "Coastal access road is obstructed by storm debris and fallen trees.",
            "uncertainty_notes": "",
        },
        "overall_limitations": "Shoreline timber wreckage present outside roadway without identifiable buildings.",
        "human_review_recommended": False,
    }
    res = assess_media(
        ing.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=_MockSDK(payload)),
    )
    assert res.assessment.human_review_required is False
    assert res.severity_score is not None
    assert res.severity_score.building_severity_score == 0.0
    assert res.severity_score.road_severity_score == 75.0
    assert res.relief_priority is not None


def test_intact_building_and_clear_road_receive_zero_damage(tmp_path: Path) -> None:
    cfg, db_file = _setup(tmp_path)
    ing = ingest_image(
        location_code="ODI-REG-01",
        raw_bytes=_sharp_png_bytes(),
        original_filename="13626_like_intact.png",
        config=cfg,
        db_path=db_file,
    )
    payload = {
        "building_damage": {
            "observed": False,
            "observation_status": "not_observed",
            "severity": "none",
            "confidence": 0.92,
            "affected_count_estimate": 0,
            "indicators": [],
            "explanation": "Intact residential roofs and walls with no structural damage visible.",
            "uncertainty_notes": "",
        },
        "road_damage": {
            "observed": False,
            "observation_status": "not_observed",
            "severity": "none",
            "confidence": 0.93,
            "blocked_or_impassable": False,
            "indicators": [],
            "explanation": "Paved street is open and passable.",
            "uncertainty_notes": "",
        },
        "overall_limitations": "Nadir view only.",
        "human_review_recommended": False,
    }
    res = assess_media(
        ing.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=_MockSDK(payload)),
    )
    assert res.severity_score is not None
    assert res.severity_score.combined_damage_severity == 0.0
    assert res.relief_priority is not None
    assert res.relief_priority.priority_tier == ReliefPriorityTier.LOW


def test_blurry_image_not_treated_as_undamaged(tmp_path: Path) -> None:
    cfg, db_file = _setup(tmp_path)
    ing = ingest_image(
        location_code="ODI-REG-01",
        raw_bytes=_blurry_png_bytes(),
        original_filename="blurry_pass.png",
        config=cfg,
        db_path=db_file,
    )
    assert ing.quality.status != QualityStatus.ANALYSABLE
    res = assess_media(
        ing.media.media_id,
        db_path=db_file,
        config=cfg,
        gemini_client=GeminiClient(cfg, sdk_client=_MockSDK({})),
    )
    assert res.assessment.human_review_required is True
    assert res.assessment.building_damage is None
    assert res.severity_score is None
    report = get_location_report("ODI-REG-01", db_file, config=cfg)
    assert report is not None
    assert report.severity.combined_damage_severity is None
    assert report.relief_priority.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA


def test_human_verification_verify_reject_preserves_ai_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AEROTRIAGE_DB_PATH", str(tmp_path / "ver.db"))
    monkeypatch.setenv("AEROTRIAGE_UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    ver_cfg, db_file = _setup(tmp_path, "ODI-REG-VER")
    m_amb = ingest_image(
        location_code="ODI-REG-VER",
        raw_bytes=_sharp_png_bytes(),
        original_filename="ambiguous.png",
        config=ver_cfg,
        db_path=db_file,
    )
    flagged_payload = {
        "building_damage": {
            "observed": True,
            "observation_status": "observed",
            "severity": "destroyed",
            "confidence": 0.95,
            "affected_count_estimate": 5,
            "indicators": ["shoreline_wreckage", "debris_pile"],
            "explanation": "Loose debris along bank misclassified without roof or slab visibility.",
            "uncertainty_notes": "",
        },
        "road_damage": {
            "observed": True,
            "observation_status": "observed",
            "severity": "major",
            "confidence": 0.9,
            "blocked_or_impassable": True,
            "indicators": ["debris_on_road"],
            "explanation": "Road obstructed by debris.",
            "uncertainty_notes": "",
        },
        "overall_limitations": "Shoreline debris obscures footprints.",
        "human_review_recommended": False,
    }
    res = assess_media(
        m_amb.media.media_id,
        db_path=db_file,
        config=ver_cfg,
        gemini_client=GeminiClient(ver_cfg, sdk_client=_MockSDK(flagged_payload)),
    )
    assert res.assessment.human_review_required is True
    assert res.severity_score is None

    # 1. Human rejects in Human Verification Centre -> rejection note required -> succeeds cleanly
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Human Verification Centre").run()
    ass_id = res.assessment.assessment_id
    at.text_input(key=f"ver_reviewer_{ass_id}").set_value("Reviewer One")
    at.selectbox(key=f"ver_decision_{ass_id}").set_value("rejected_unusable")
    at.button(key=f"FormSubmitter:ver_form_{ass_id}-Submit Verification Decision").click().run()
    assert any("rejection reason" in e.value.lower() for e in at.error)

    at.text_input(key=f"ver_reviewer_{ass_id}").set_value("Reviewer One")
    at.selectbox(key=f"ver_decision_{ass_id}").set_value("rejected_unusable")
    at.text_area(key=f"ver_notes_{ass_id}").set_value("Loose shoreline wreckage only; not buildings.")
    at.button(key=f"FormSubmitter:ver_form_{ass_id}-Submit Verification Decision").click().run()
    assert any("Saved verification" in s.value for s in at.success)

    # Original AI record stays intact and location score remains insufficient_data (never fabricated)
    stored_ai = get_image_assessment(ass_id, db_file)
    assert stored_ai is not None and stored_ai.building_damage is not None
    assert stored_ai.building_damage.severity == DamageSeverityLevel.DESTROYED
    rep_after_reject = get_location_report("ODI-REG-VER", db_file)
    assert rep_after_reject is not None
    assert rep_after_reject.severity.combined_damage_severity is None
    assert rep_after_reject.relief_priority.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA

    # 2. Subsequent human override approves road blockage while clearing building damage -> history preserved
    _, scored = submit_human_verification(
        assessment_id=ass_id,
        status=VerificationStatus.OVERRIDDEN,
        reviewer_name="Senior Reviewer",
        building_severity_override=DamageSeverityLevel.NONE,
        road_severity_override=DamageSeverityLevel.MAJOR,
        notes="Confirmed no buildings present; road majorly blocked.",
        db_path=db_file,
        config=ver_cfg,
    )
    assert scored is not None
    assert scored.severity.building_severity_score == 0.0
    assert scored.severity.road_severity_score == 75.0
    assert len(list_human_verifications(db_file, location_code="ODI-REG-VER")) == 2
    assert len(list_severity_assessments("ODI-REG-VER", db_file)) == 2

    # 3. Reviewer can also explicitly APPROVE an uncertain/flagged finding after inspection
    ver_app, scored_app = submit_human_verification(
        assessment_id=ass_id,
        status=VerificationStatus.APPROVED,
        reviewer_name="Auditor Two",
        notes="Reviewed raw capture and approved provisional assessment.",
        db_path=db_file,
        config=ver_cfg,
    )
    assert ver_app.status == VerificationStatus.APPROVED
    assert scored_app is not None
    assert scored_app.severity.combined_damage_severity is not None
    assert len(list_human_verifications(db_file, location_code="ODI-REG-VER")) == 3


def test_legacy_database_without_human_review_reasons_col_reads_cleanly(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "legacy.db")
    save_location(
        LocationRecord(
            location_code="ODI-LEG-01",
            area_name="Legacy Ward",
            district="Cuttack",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path)
    ing = ingest_image(
        location_code="ODI-LEG-01",
        raw_bytes=_sharp_png_bytes(),
        original_filename="legacy.png",
        config=cfg,
        db_path=db_file,
    )
    res = assess_media(
        ing.media.media_id,
        db_path=db_file,
        config=cfg.model_copy(update={"gemini_api_key": "dummy", "gemini_model": "gemini-3.5-flash"}),
        gemini_client=GeminiClient(
            cfg.model_copy(update={"gemini_api_key": "dummy", "gemini_model": "gemini-3.5-flash"}),
            sdk_client=_MockSDK(
                {
                    "building_damage": {
                        "observed": False,
                        "observation_status": "not_observed",
                        "severity": "none",
                        "confidence": 0.9,
                        "affected_count_estimate": 0,
                        "indicators": [],
                        "explanation": "Intact.",
                        "uncertainty_notes": "",
                    },
                    "road_damage": {
                        "observed": False,
                        "observation_status": "not_observed",
                        "severity": "none",
                        "confidence": 0.9,
                        "blocked_or_impassable": False,
                        "indicators": [],
                        "explanation": "Clear.",
                        "uncertainty_notes": "",
                    },
                    "overall_limitations": "",
                    "human_review_recommended": False,
                }
            ),
        ),
    )
    # Simulate an older pre-Step-10 DB schema by dropping human_review_reasons_json column
    with sqlite3.connect(db_file) as conn:
        conn.execute("ALTER TABLE image_assessments DROP COLUMN human_review_reasons_json;")

    # Reading before migration succeeds cleanly (backward compatible)
    loaded_before = get_image_assessment(res.assessment.assessment_id, db_file)
    assert loaded_before is not None
    assert loaded_before.human_review_reasons == []

    # Running init_database migrates safely and preserves record
    init_database(db_file)
    loaded_after = get_image_assessment(res.assessment.assessment_id, db_file)
    assert loaded_after is not None
    assert loaded_after.assessment_id == res.assessment.assessment_id
