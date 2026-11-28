"""Unit and persistence tests for explainable prototype relief-priority scoring."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from config import ReliefPriorityThresholdsConfig, ScoringWeightsConfig
from db.database import (
    get_connection,
    init_database,
    list_relief_priorities,
    save_human_verification,
    save_image_assessment,
    save_location,
    save_media_record,
)
from schemas import (
    BuildingDamageObservation,
    DamageSeverityLevel,
    DataOrigin,
    HumanVerificationRecord,
    ImageDamageAssessment,
    ImageQualityAssessment,
    LocationRecord,
    MediaRecord,
    QualityIssue,
    QualityStatus,
    ReliefPriorityTier,
    RoadDamageObservation,
    VerificationStatus,
)
from scoring.relief_priority import (
    assign_priority_tier,
    calculate_relief_priority,
    score_location_and_persist,
)
from scoring.severity import calculate_location_severity


def _make_assessment(
    assessment_id: str,
    media_id: str,
    location_code: str = "ODI-PRI-01",
    *,
    status: QualityStatus = QualityStatus.ANALYSABLE,
    building: DamageSeverityLevel | None = None,
    road: DamageSeverityLevel | None = None,
    road_blocked: bool = False,
) -> ImageDamageAssessment:
    issues = [QualityIssue.HAZE] if status == QualityStatus.UNCERTAIN else (
        [QualityIssue.BLUR] if status == QualityStatus.UNUSABLE else []
    )
    review_req = status != QualityStatus.ANALYSABLE
    skip_reason = "Unusable image quality." if status == QualityStatus.UNUSABLE else None

    return ImageDamageAssessment(
        assessment_id=assessment_id,
        media_id=media_id,
        location_code=location_code,
        quality=ImageQualityAssessment(
            media_id=media_id,
            status=status,
            issues=issues,
            blur_score=160.0 if status == QualityStatus.ANALYSABLE else 20.0,
            haze_score=0.1 if status == QualityStatus.ANALYSABLE else 0.7,
            width=1280,
            height=720,
            brightness_score=130.0,
            obstruction_score=0.05,
            requires_human_review=review_req,
            preserved_original_path=f"data/uploads/{location_code}/{media_id}.jpg",
        ),
        building_damage=(
            BuildingDamageObservation(
                observed=building != DamageSeverityLevel.NONE,
                severity=building,
                confidence=0.85,
                explanation=f"Building {building.value}",
            )
            if building is not None and status != QualityStatus.UNUSABLE
            else None
        ),
        road_damage=(
            RoadDamageObservation(
                observed=road != DamageSeverityLevel.NONE,
                severity=road,
                confidence=0.82,
                blocked_or_impassable=road_blocked,
                explanation=f"Road {road.value}",
            )
            if road is not None and status != QualityStatus.UNUSABLE
            else None
        ),
        assessment_skipped_reason=skip_reason,
        human_review_required=review_req,
        created_at=datetime(2026, 11, 20, 10, 0, tzinfo=timezone.utc),
    )


def test_higher_building_road_and_blockage_increase_priority_score() -> None:
    low_bldg = calculate_relief_priority(
        "ODI-PRI-01",
        [_make_assessment("a1", "m1", building=DamageSeverityLevel.MINOR, road=DamageSeverityLevel.NONE)],
    )
    high_bldg = calculate_relief_priority(
        "ODI-PRI-01",
        [_make_assessment("a1", "m1", building=DamageSeverityLevel.DESTROYED, road=DamageSeverityLevel.NONE)],
    )
    assert high_bldg.priority_score is not None and low_bldg.priority_score is not None
    assert high_bldg.priority_score > low_bldg.priority_score

    passable_road = calculate_relief_priority(
        "ODI-PRI-01",
        [
            _make_assessment(
                "a1",
                "m1",
                building=DamageSeverityLevel.MODERATE,
                road=DamageSeverityLevel.MINOR,
                road_blocked=False,
            )
        ],
    )
    severe_blocked_road = calculate_relief_priority(
        "ODI-PRI-01",
        [
            _make_assessment(
                "a1",
                "m1",
                building=DamageSeverityLevel.MODERATE,
                road=DamageSeverityLevel.MAJOR,
                road_blocked=True,
            )
        ],
    )
    assert severe_blocked_road.priority_score is not None and passable_road.priority_score is not None
    assert severe_blocked_road.priority_score > passable_road.priority_score


def test_missing_inputs_not_converted_to_zero_and_weights_normalized() -> None:
    # Building ONLY (road observation is None): road_severity and road_connectivity_disruption must be excluded
    res = calculate_relief_priority(
        "ODI-PRI-01",
        [_make_assessment("a1", "m1", building=DamageSeverityLevel.DESTROYED, road=None)],
    )
    assert res.priority_score is not None
    assert sum(res.weights_used.values()) == pytest.approx(1.0, abs=1e-4)
    assert "road_severity" not in res.weights_used
    assert "road_connectivity_disruption" not in res.weights_used
    assert res.structured_explanation is not None
    assert res.structured_explanation.component_values["road_severity"] is None
    assert res.structured_explanation.component_values["road_connectivity_disruption"] is None


def test_unusable_images_and_poor_quality_do_not_inflate_severity_or_score() -> None:
    clean_only = [
        _make_assessment(
            "a1",
            "m1",
            building=DamageSeverityLevel.MODERATE,
            road=DamageSeverityLevel.MODERATE,
        )
    ]
    with_poor_quality = clean_only + [
        _make_assessment("a2", "m2", status=QualityStatus.UNUSABLE),
        _make_assessment(
            "a3",
            "m3",
            status=QualityStatus.UNCERTAIN,
            building=DamageSeverityLevel.DESTROYED,
            road=DamageSeverityLevel.DESTROYED,
        ),
    ]

    sev_clean = calculate_location_severity(clean_only)
    sev_mixed = calculate_location_severity(with_poor_quality)
    assert sev_mixed.combined_damage_severity == sev_clean.combined_damage_severity

    pri_clean = calculate_relief_priority("ODI-PRI-01", clean_only)
    pri_mixed = calculate_relief_priority("ODI-PRI-01", with_poor_quality)
    assert pri_clean.priority_score is not None and pri_mixed.priority_score is not None
    # Poor-quality captures lower evidence_reliability rather than inflating damage or priority
    assert pri_mixed.priority_score <= pri_clean.priority_score


def test_insufficient_evidence_returns_insufficient_data() -> None:
    res_empty = calculate_relief_priority("ODI-PRI-01", [])
    assert res_empty.priority_score is None
    assert res_empty.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA

    res_unusable = calculate_relief_priority(
        "ODI-PRI-01",
        [_make_assessment("a1", "m1", status=QualityStatus.UNUSABLE)],
    )
    assert res_unusable.priority_score is None
    assert res_unusable.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA
    assert res_unusable.structured_explanation is not None
    assert res_unusable.structured_explanation.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA


def test_weight_and_threshold_validation_rejects_invalid_configs() -> None:
    with pytest.raises(ValidationError):
        ScoringWeightsConfig(priority_building_weight=-0.1)

    with pytest.raises(ValidationError):
        ScoringWeightsConfig(building_severity_weight=-0.2)

    with pytest.raises(ValidationError, match="Sum of relief priority weights"):
        ScoringWeightsConfig(
            priority_building_weight=0.0,
            priority_road_severity_weight=0.0,
            priority_road_blockage_weight=0.0,
            priority_evidence_reliability_weight=0.0,
        )

    with pytest.raises(ValidationError, match="At least one of building_severity_weight"):
        ScoringWeightsConfig(building_severity_weight=0.0, road_severity_weight=0.0)

    with pytest.raises(ValidationError, match="critical_min_score >= high_min_score"):
        ReliefPriorityThresholdsConfig(
            critical_min_score=40.0, high_min_score=60.0, medium_min_score=20.0
        )


def test_priority_tiers_follow_configured_thresholds() -> None:
    thresholds = ReliefPriorityThresholdsConfig(
        critical_min_score=80.0, high_min_score=55.0, medium_min_score=30.0
    )
    assert assign_priority_tier(None, thresholds) == ReliefPriorityTier.INSUFFICIENT_DATA
    assert assign_priority_tier(85.0, thresholds) == ReliefPriorityTier.CRITICAL
    assert assign_priority_tier(60.0, thresholds) == ReliefPriorityTier.HIGH
    assert assign_priority_tier(40.0, thresholds) == ReliefPriorityTier.MEDIUM
    assert assign_priority_tier(15.0, thresholds) == ReliefPriorityTier.LOW


def test_human_verification_overrides_and_rejections_preserve_ai_records(
    tmp_path: Path,
) -> None:
    db_file = init_database(tmp_path / "override.db")
    save_location(
        LocationRecord(
            location_code="ODI-PRI-01",
            area_name="Override Ward",
            district="Balasore",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    for mid in ("m1", "m2"):
        save_media_record(
            MediaRecord(
                media_id=mid,
                location_code="ODI-PRI-01",
                original_filename=f"{mid}.jpg",
                preserved_original_path=f"data/uploads/ODI-PRI-01/{mid}.jpg",
                origin=DataOrigin.UPLOADED,
            ),
            db_file,
        )

    a1 = _make_assessment(
        "a1", "m1", building=DamageSeverityLevel.MINOR, road=DamageSeverityLevel.MINOR
    )
    a2 = _make_assessment(
        "a2", "m2", building=DamageSeverityLevel.MAJOR, road=DamageSeverityLevel.MAJOR
    )
    save_image_assessment(a1, db_file)
    save_image_assessment(a2, db_file)

    # Human overrides a1 upward to DESTROYED and rejects a2 as unusable
    save_human_verification(
        HumanVerificationRecord(
            verification_id="v1",
            media_id="m1",
            assessment_id="a1",
            location_code="ODI-PRI-01",
            status=VerificationStatus.OVERRIDDEN,
            reviewer_name="Odisha Reviewer",
            building_severity_override=DamageSeverityLevel.DESTROYED,
            road_severity_override=DamageSeverityLevel.MAJOR,
            notes="Verified collapse on raw upload.",
            original_image_path="data/uploads/ODI-PRI-01/m1.jpg",
        ),
        db_file,
    )
    save_human_verification(
        HumanVerificationRecord(
            verification_id="v2",
            media_id="m2",
            assessment_id="a2",
            location_code="ODI-PRI-01",
            status=VerificationStatus.REJECTED_UNUSABLE,
            reviewer_name="Odisha Reviewer",
            notes="Motion artifact missed by automated check.",
            original_image_path="data/uploads/ODI-PRI-01/m2.jpg",
        ),
        db_file,
    )

    result = score_location_and_persist("ODI-PRI-01", db_path=db_file)
    # Only m1 contributes, using human overrides: building=100.0, road=75.0
    assert result.severity.building_severity_score == 100.0
    assert result.severity.road_severity_score == 75.0
    assert result.severity.unusable_image_count == 1
    assert result.relief_priority.is_scientifically_validated is False
    assert "not scientifically validated" in result.relief_priority.disclaimer.lower()

    persisted_priorities = list_relief_priorities("ODI-PRI-01", db_file)
    assert len(persisted_priorities) == 1
    saved_pri = persisted_priorities[0]
    assert saved_pri.is_scientifically_validated is False
    assert saved_pri.disclaimer == result.relief_priority.disclaimer
    assert saved_pri.structured_explanation is not None
    assert saved_pri.structured_explanation.human_review_counts["overridden"] == 1
    assert saved_pri.structured_explanation.human_review_counts["rejected_unusable"] == 1
    assert saved_pri.structured_explanation.weighted_contributions


def test_additive_migration_for_existing_db_without_structured_explanation_col(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "legacy_step2.db"
    # Simulate an older Step 2 database missing structured_explanation_json
    with get_connection(db_file) as conn:
        conn.executescript(
            """
            CREATE TABLE locations (
                location_code TEXT PRIMARY KEY,
                area_name TEXT NOT NULL,
                district TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                coordinate_source TEXT,
                origin TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE media_records (
                media_id TEXT PRIMARY KEY,
                location_code TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                preserved_original_path TEXT NOT NULL,
                media_type TEXT NOT NULL,
                source_video_path TEXT,
                capture_phase TEXT NOT NULL,
                origin TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE image_quality_assessments (
                quality_id TEXT PRIMARY KEY,
                media_id TEXT NOT NULL,
                status TEXT NOT NULL,
                issues_json TEXT NOT NULL,
                blur_score REAL NOT NULL,
                haze_score REAL NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                brightness_score REAL NOT NULL,
                obstruction_score REAL NOT NULL,
                requires_human_review INTEGER NOT NULL,
                preserved_original_path TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                assessed_at TEXT NOT NULL
            );
            CREATE TABLE damage_severity_assessments (
                severity_assessment_id TEXT PRIMARY KEY,
                location_code TEXT NOT NULL,
                building_severity_score REAL,
                road_severity_score REAL,
                combined_damage_severity REAL,
                analysable_image_count INTEGER NOT NULL,
                uncertain_image_count INTEGER NOT NULL,
                unusable_image_count INTEGER NOT NULL,
                explanation TEXT NOT NULL,
                origin TEXT NOT NULL,
                assessed_at TEXT NOT NULL
            );
            CREATE TABLE relief_priority_assessments (
                priority_assessment_id TEXT PRIMARY KEY,
                location_code TEXT NOT NULL,
                severity_assessment_id TEXT,
                priority_score REAL,
                priority_tier TEXT NOT NULL,
                weights_used_json TEXT NOT NULL,
                is_scientifically_validated INTEGER NOT NULL,
                disclaimer TEXT NOT NULL,
                explanation TEXT NOT NULL,
                origin TEXT NOT NULL,
                assessed_at TEXT NOT NULL
            );
            """
        )

    init_database(db_file)
    with get_connection(db_file) as conn:
        sev_cols = {
            r["name"]
            for r in conn.execute("PRAGMA table_info(damage_severity_assessments);").fetchall()
        }
        pri_cols = {
            r["name"]
            for r in conn.execute("PRAGMA table_info(relief_priority_assessments);").fetchall()
        }
    assert "structured_explanation_json" in sev_cols
    assert "structured_explanation_json" in pri_cols
