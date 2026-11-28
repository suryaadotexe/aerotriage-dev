"""Unit and persistence tests for explainable building and road damage severity scoring."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from config import ScoringWeightsConfig
from db.database import (
    get_connection,
    init_database,
    list_severity_assessments,
    save_image_assessment,
    save_location,
    save_media_record,
)
from schemas import (
    BuildingDamageObservation,
    DamageSeverityLevel,
    DataOrigin,
    ImageDamageAssessment,
    ImageQualityAssessment,
    LocationRecord,
    MediaRecord,
    QualityIssue,
    QualityStatus,
    RoadDamageObservation,
)
from scoring.relief_priority import score_location_and_persist
from scoring.severity import (
    SEVERITY_NUMERIC_MAP,
    calculate_building_severity,
    calculate_location_severity,
    calculate_road_severity,
    prepare_location_evidence,
    severity_to_numeric,
    severity_to_score_100,
)


def _make_assessment(
    assessment_id: str,
    media_id: str,
    location_code: str = "ODI-TEST-01",
    *,
    status: QualityStatus = QualityStatus.ANALYSABLE,
    building: DamageSeverityLevel | None = None,
    road: DamageSeverityLevel | None = None,
    road_blocked: bool = False,
    created_at: datetime | None = None,
) -> ImageDamageAssessment:
    issues = []
    skip_reason = None
    review_req = False
    if status == QualityStatus.UNCERTAIN:
        issues = [QualityIssue.HAZE]
        review_req = True
    elif status == QualityStatus.UNUSABLE:
        issues = [QualityIssue.BLUR]
        skip_reason = "Unusable due to severe blur."
        review_req = True

    bldg_obs = (
        BuildingDamageObservation(
            observed=building != DamageSeverityLevel.NONE,
            severity=building,
            confidence=0.85,
            explanation=f"Building severity {building.value}",
        )
        if building is not None and status != QualityStatus.UNUSABLE
        else None
    )
    road_obs = (
        RoadDamageObservation(
            observed=road != DamageSeverityLevel.NONE,
            severity=road,
            confidence=0.82,
            blocked_or_impassable=road_blocked,
            explanation=f"Road severity {road.value}",
        )
        if road is not None and status != QualityStatus.UNUSABLE
        else None
    )

    return ImageDamageAssessment(
        assessment_id=assessment_id,
        media_id=media_id,
        location_code=location_code,
        quality=ImageQualityAssessment(
            media_id=media_id,
            status=status,
            issues=issues,
            blur_score=150.0 if status == QualityStatus.ANALYSABLE else 20.0,
            haze_score=0.1 if status == QualityStatus.ANALYSABLE else 0.7,
            width=1280,
            height=720,
            brightness_score=125.0,
            obstruction_score=0.05,
            requires_human_review=review_req,
            preserved_original_path=f"data/uploads/{location_code}/{media_id}.jpg",
        ),
        building_damage=bldg_obs,
        road_damage=road_obs,
        assessment_skipped_reason=skip_reason,
        human_review_required=review_req,
        created_at=created_at or datetime(2026, 11, 20, 8, 0, tzinfo=timezone.utc),
    )


def test_all_five_severity_labels_map_correctly() -> None:
    expected = {
        DamageSeverityLevel.NONE: (0, 0.0),
        DamageSeverityLevel.MINOR: (1, 25.0),
        DamageSeverityLevel.MODERATE: (2, 50.0),
        DamageSeverityLevel.MAJOR: (3, 75.0),
        DamageSeverityLevel.DESTROYED: (4, 100.0),
    }
    assert set(SEVERITY_NUMERIC_MAP.keys()) == set(expected.keys())
    for level, (num, pct) in expected.items():
        assert severity_to_numeric(level) == num
        assert severity_to_score_100(level) == pct


def test_missing_severity_is_not_treated_as_none() -> None:
    with pytest.raises(ValueError, match="Missing severity"):
        severity_to_numeric(None)  # type: ignore[arg-type]

    # One image has building=MAJOR and missing road (None); must NOT dilute road=0
    a1 = _make_assessment(
        "a1", "m1", building=DamageSeverityLevel.MAJOR, road=None
    )
    score = calculate_location_severity([a1])
    assert score.building_severity_score == 75.0
    assert score.road_severity_score is None
    assert score.combined_damage_severity == 75.0
    assert score.structured_explanation is not None
    assert score.structured_explanation.component_values["road_severity"] is None
    assert any("road observation missing" in msg for msg in score.structured_explanation.missing_or_excluded_evidence)


def test_building_and_road_severity_aggregated_independently() -> None:
    a1 = _make_assessment(
        "a1", "m1", building=DamageSeverityLevel.DESTROYED, road=DamageSeverityLevel.MINOR
    )
    a2 = _make_assessment(
        "a2", "m2", building=DamageSeverityLevel.MODERATE, road=None
    )
    summary = prepare_location_evidence([a1, a2])
    b_res = calculate_building_severity(summary)
    r_res = calculate_road_severity(summary)

    # Building mean: (100 + 50) / 2 = 75.0; Road only supported by a1: 25.0
    assert b_res.score_100 == 75.0
    assert b_res.supporting_unit_count == 2
    assert r_res.score_100 == 25.0
    assert r_res.supporting_unit_count == 1

    weights = ScoringWeightsConfig(building_severity_weight=0.6, road_severity_weight=0.4)
    combined = calculate_location_severity([a1, a2], weights=weights)
    assert combined.building_severity_score == 75.0
    assert combined.road_severity_score == 25.0
    assert combined.combined_damage_severity == pytest.approx(55.0)


def test_no_analysable_evidence_has_no_combined_severity_score() -> None:
    empty_score = calculate_location_severity([])
    assert empty_score.combined_damage_severity is None
    assert empty_score.building_severity_score is None
    assert empty_score.road_severity_score is None

    unusable_only = _make_assessment("a-un", "m-un", status=QualityStatus.UNUSABLE)
    unusable_score = calculate_location_severity([unusable_only])
    assert unusable_score.combined_damage_severity is None
    assert unusable_score.unusable_image_count == 1
    assert "withheld" in unusable_score.explanation.lower()


def test_unusable_and_uncertain_images_never_dilute_or_count_as_analysable() -> None:
    analysable = _make_assessment(
        "a1", "m1", building=DamageSeverityLevel.MAJOR, road=DamageSeverityLevel.MAJOR
    )
    unusable_1 = _make_assessment("a2", "m2", status=QualityStatus.UNUSABLE)
    unusable_2 = _make_assessment("a3", "m3", status=QualityStatus.UNUSABLE)
    uncertain_only = _make_assessment(
        "a4",
        "m4",
        status=QualityStatus.UNCERTAIN,
        building=DamageSeverityLevel.NONE,
        road=DamageSeverityLevel.NONE,
    )

    # Uncertain-only location must NOT silently treat uncertain as analysable
    uncertain_score = calculate_location_severity([uncertain_only])
    assert uncertain_score.analysable_image_count == 0
    assert uncertain_score.uncertain_image_count == 1
    assert uncertain_score.combined_damage_severity is None

    # Adding unusable & uncertain images must NOT dilute the analysable MAJOR=75.0 score
    mixed_score = calculate_location_severity(
        [analysable, unusable_1, unusable_2, uncertain_only]
    )
    assert mixed_score.analysable_image_count == 1
    assert mixed_score.uncertain_image_count == 1
    assert mixed_score.unusable_image_count == 2
    assert mixed_score.building_severity_score == 75.0
    assert mixed_score.road_severity_score == 75.0
    assert mixed_score.combined_damage_severity == 75.0


def test_repeated_video_frames_not_counted_as_independent_incidents() -> None:
    video_path = "data/uploads/ODI-TEST-01/drone_pass.avi"
    media_records = [
        MediaRecord(
            media_id=f"vf-{i}",
            location_code="ODI-TEST-01",
            original_filename=f"frame_{i}.png",
            preserved_original_path=f"data/uploads/ODI-TEST-01/vf-{i}.jpg",
            media_type="video_frame",
            source_video_path=video_path,
            frame_timestamp_seconds=float(i * 2),
            origin=DataOrigin.UPLOADED,
        )
        for i in range(4)
    ] + [
        MediaRecord(
            media_id="still-1",
            location_code="ODI-TEST-01",
            original_filename="still.jpg",
            preserved_original_path="data/uploads/ODI-TEST-01/still-1.jpg",
            media_type="image",
            origin=DataOrigin.UPLOADED,
        )
    ]

    # 4 video frames with MINOR (25.0) + 1 independent still image with DESTROYED (100.0)
    assessments = [
        _make_assessment(
            f"av-{i}", f"vf-{i}", building=DamageSeverityLevel.MINOR, road=None
        )
        for i in range(4)
    ] + [
        _make_assessment(
            "as-1", "still-1", building=DamageSeverityLevel.DESTROYED, road=None
        )
    ]

    score = calculate_location_severity(assessments, media_records=media_records)

    # Collapsed to 2 evidence units (1 video pass = 25.0, 1 still = 100.0) -> mean 62.5 (not 40.0!)
    assert score.analysable_image_count == 5
    assert score.building_severity_score == 62.5
    assert score.structured_explanation is not None
    assert score.structured_explanation.evidence_counts["independent_evidence_units"] == 2
    assert score.structured_explanation.evidence_counts["video_frames_collapsed"] == 3


def test_historical_severity_snapshots_preserved_in_sqlite(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "hist.db")
    save_location(
        LocationRecord(
            location_code="ODI-UPL-HIST",
            area_name="Test Ward",
            district="Puri",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    save_media_record(
        MediaRecord(
            media_id="m1",
            location_code="ODI-UPL-HIST",
            original_filename="m1.jpg",
            preserved_original_path="data/uploads/ODI-UPL-HIST/m1.jpg",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    t1 = datetime(2026, 11, 20, 8, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(hours=1)
    save_image_assessment(
        _make_assessment(
            "a1",
            "m1",
            "ODI-UPL-HIST",
            building=DamageSeverityLevel.MINOR,
            road=DamageSeverityLevel.MINOR,
            created_at=t1,
        ),
        db_file,
    )

    first = score_location_and_persist("ODI-UPL-HIST", db_path=db_file, assessed_at=t1)

    # Add a second image assessment with higher severity and score again
    save_media_record(
        MediaRecord(
            media_id="m2",
            location_code="ODI-UPL-HIST",
            original_filename="m2.jpg",
            preserved_original_path="data/uploads/ODI-UPL-HIST/m2.jpg",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    save_image_assessment(
        _make_assessment(
            "a2",
            "m2",
            "ODI-UPL-HIST",
            building=DamageSeverityLevel.DESTROYED,
            road=DamageSeverityLevel.MAJOR,
            road_blocked=True,
            created_at=t2,
        ),
        db_file,
    )

    second = score_location_and_persist("ODI-UPL-HIST", db_path=db_file, assessed_at=t2)

    assert first.severity_assessment_id != second.severity_assessment_id
    history = list_severity_assessments("ODI-UPL-HIST", db_file)
    assert len(history) == 2
    assert history[0].combined_damage_severity == 25.0
    assert history[1].combined_damage_severity > 25.0
    assert history[1].structured_explanation is not None

    # Verify additive migration check also adds structured_explanation_json if missing
    with get_connection(db_file) as conn:
        cols = {
            r["name"]
            for r in conn.execute("PRAGMA table_info(damage_severity_assessments);").fetchall()
        }
    assert "structured_explanation_json" in cols
