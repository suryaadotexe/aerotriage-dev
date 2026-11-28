"""Unit and persistence tests for coordinate validation and read-only map data preparation."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from data.sample_odisha import seed_simulated_sample_data
from db.database import (
    init_database,
    save_damage_severity_assessment,
    save_human_verification,
    save_image_assessment,
    save_location,
    save_media_record,
    save_relief_priority_assessment,
)
from mapping.map_data import prepare_map_dataset, prepare_map_points_from_reports
from mapping.street_view import is_valid_lat_lon
from schemas import (
    BuildingDamageObservation,
    DamageSeverityLevel,
    DamageSeverityScore,
    DataOrigin,
    GeoCoordinate,
    HumanVerificationRecord,
    ImageDamageAssessment,
    ImageQualityAssessment,
    LocationAssessmentReport,
    LocationRecord,
    MediaRecord,
    QualityStatus,
    ReliefPriorityScore,
    ReliefPriorityTier,
    RoadDamageObservation,
    VerificationStatus,
)


def test_coordinate_validation_bounds_and_provenance() -> None:
    # Valid Odisha coordinates
    assert is_valid_lat_lon(19.8135, 85.8312) is True
    assert is_valid_lat_lon(-90.0, 180.0) is True

    # Missing, NaN, infinite, and out-of-range coordinates rejected
    assert is_valid_lat_lon(None, 85.83) is False
    assert is_valid_lat_lon(19.81, None) is False
    assert is_valid_lat_lon(math.nan, 85.83) is False
    assert is_valid_lat_lon(19.81, math.inf) is False
    assert is_valid_lat_lon(91.0, 85.83) is False
    assert is_valid_lat_lon(-90.5, 85.83) is False
    assert is_valid_lat_lon(19.81, 181.0) is False
    assert is_valid_lat_lon(19.81, -180.1) is False

    with pytest.raises(ValidationError):
        GeoCoordinate(latitude=95.0, longitude=85.0, source="user_supplied")
    with pytest.raises(ValidationError):
        GeoCoordinate(latitude=20.0, longitude=190.0, source="user_supplied")


def test_prepare_map_dataset_with_simulated_sample_data(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "map_sim.db")
    seed_simulated_sample_data(db_file)

    dataset = prepare_map_dataset(db_path=db_file)

    # 3 simulated locations have coordinates (Puri, Kendrapara, Balasore); Ganjam has None
    assert len(dataset.plotted_points) == 3
    assert len(dataset.excluded_locations) == 1
    assert dataset.contains_simulated_data is True
    assert dataset.plotted_simulated_count == 3
    assert dataset.plotted_uploaded_count == 0
    assert any("simulated" in w.lower() for w in dataset.data_warnings)

    excluded = dataset.excluded_locations[0]
    assert excluded.location_code == "ODI-SIM-GANJ-04"
    assert excluded.coordinate_valid is False
    assert excluded.combined_damage_severity is None
    assert excluded.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA
    assert "never inferred" in (excluded.exclusion_reason or "").lower()

    # Puri should select the LATEST (t2) historical snapshot, not t1
    puri = next(p for p in dataset.plotted_points if p.location_code == "ODI-SIM-PURI-01")
    assert puri.combined_damage_severity == 57.2
    assert puri.building_severity_score == 68.0
    assert puri.road_severity_score == 44.0
    assert puri.priority_score == 79.5
    assert puri.priority_tier == ReliefPriorityTier.CRITICAL
    assert puri.analysable_image_count == 1
    assert puri.uncertain_image_count == 1
    assert puri.unusable_image_count == 1
    assert puri.origin == DataOrigin.SIMULATED
    assert puri.coordinate_source == "simulated_sample"
    # Ensure safe references only (filenames/IDs, no OS filesystem directories)
    assert all("/" not in ref and "\\" not in ref for ref in puri.media_references)


def test_uploaded_vs_simulated_and_latest_snapshot_selection(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "map_upl.db")
    t1 = datetime(2026, 11, 22, 8, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(hours=2)

    save_location(
        LocationRecord(
            location_code="ODI-UPL-M01",
            area_name="Uploaded Coastal Ward",
            district="Jagatsinghpur",
            coordinates=GeoCoordinate(
                latitude=20.255, longitude=86.170, source="user_supplied"
            ),
            origin=DataOrigin.UPLOADED,
            created_at=t1,
        ),
        db_file,
    )
    save_location(
        LocationRecord(
            location_code="ODI-UPL-NOCOORD",
            area_name="Uploaded Unmapped Ward",
            district="Bhadrak",
            coordinates=None,
            origin=DataOrigin.UPLOADED,
            created_at=t1,
        ),
        db_file,
    )
    save_media_record(
        MediaRecord(
            media_id="med-m01",
            location_code="ODI-UPL-M01",
            original_filename="ward_a.jpg",
            preserved_original_path="C:/private/secret/uploads/ward_a.jpg",
            origin=DataOrigin.UPLOADED,
            created_at=t1,
        ),
        db_file,
    )
    save_image_assessment(
        ImageDamageAssessment(
            assessment_id="ass-m01",
            media_id="med-m01",
            location_code="ODI-UPL-M01",
            quality=ImageQualityAssessment(
                media_id="med-m01",
                status=QualityStatus.ANALYSABLE,
                issues=[],
                blur_score=190.0,
                haze_score=0.1,
                width=1280,
                height=720,
                brightness_score=130.0,
                obstruction_score=0.05,
                requires_human_review=False,
                preserved_original_path="C:/private/secret/uploads/ward_a.jpg",
            ),
            building_damage=BuildingDamageObservation(
                observed=True,
                severity=DamageSeverityLevel.MAJOR,
                confidence=0.85,
                explanation="Major roof loss.",
            ),
            road_damage=RoadDamageObservation(
                observed=False,
                severity=DamageSeverityLevel.NONE,
                confidence=0.90,
                blocked_or_impassable=False,
                explanation="Road clear.",
            ),
            created_at=t1,
        ),
        db_file,
    )
    save_human_verification(
        HumanVerificationRecord(
            verification_id="ver-m01",
            media_id="med-m01",
            assessment_id="ass-m01",
            location_code="ODI-UPL-M01",
            status=VerificationStatus.APPROVED,
            reviewer_name="District Analyst",
            original_image_path="C:/private/secret/uploads/ward_a.jpg",
            reviewed_at=t1,
        ),
        db_file,
    )

    # Save two chronological snapshots; map must pick t2
    sev1 = save_damage_severity_assessment(
        "ODI-UPL-M01",
        DamageSeverityScore(
            building_severity_score=50.0,
            road_severity_score=0.0,
            combined_damage_severity=27.5,
            analysable_image_count=1,
            explanation="Initial",
        ),
        db_file,
        assessed_at=t1,
    )
    sev2 = save_damage_severity_assessment(
        "ODI-UPL-M01",
        DamageSeverityScore(
            building_severity_score=75.0,
            road_severity_score=0.0,
            combined_damage_severity=41.25,
            analysable_image_count=1,
            explanation="Updated",
        ),
        db_file,
        assessed_at=t2,
    )
    save_relief_priority_assessment(
        "ODI-UPL-M01",
        ReliefPriorityScore(
            priority_score=40.0,
            priority_tier=ReliefPriorityTier.MEDIUM,
            weights_used={"building_severity": 1.0},
            explanation="Initial",
        ),
        db_file,
        severity_assessment_id=sev1,
        assessed_at=t1,
    )
    save_relief_priority_assessment(
        "ODI-UPL-M01",
        ReliefPriorityScore(
            priority_score=55.0,
            priority_tier=ReliefPriorityTier.HIGH,
            weights_used={"building_severity": 1.0},
            explanation="Updated",
        ),
        db_file,
        severity_assessment_id=sev2,
        assessed_at=t2,
    )

    dataset = prepare_map_dataset(db_path=db_file, include_simulated=False)

    assert dataset.contains_simulated_data is False
    assert dataset.plotted_uploaded_count == 1
    assert len(dataset.excluded_locations) == 1
    pt = dataset.plotted_points[0]
    assert pt.combined_damage_severity == 41.25
    assert pt.priority_score == 55.0
    assert pt.priority_tier == ReliefPriorityTier.HIGH
    assert pt.human_review_status == "verified"
    assert pt.verified_count == 1
    # Internal filesystem path C:/private/secret/... must NEVER appear in media_references
    assert all("private" not in ref for ref in pt.media_references)

    # Excluded location retains missing scores as None (not zero)
    no_coord = dataset.excluded_locations[0]
    assert no_coord.combined_damage_severity is None
    assert no_coord.priority_score is None
    assert no_coord.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA


def test_prepare_map_points_from_in_memory_reports_preserves_missing_values() -> None:
    report = LocationAssessmentReport(
        location=LocationRecord(
            location_code="ODI-MEM-01",
            area_name="In-Memory Location",
            district="Cuttack",
            coordinates=GeoCoordinate(
                latitude=20.4625, longitude=85.8829, source="exif"
            ),
            origin=DataOrigin.UPLOADED,
        ),
        severity=DamageSeverityScore(
            building_severity_score=None,
            road_severity_score=None,
            combined_damage_severity=None,
            analysable_image_count=0,
            uncertain_image_count=1,
            unusable_image_count=0,
            explanation="Only uncertain imagery.",
        ),
        relief_priority=ReliefPriorityScore(
            priority_score=None,
            priority_tier=ReliefPriorityTier.INSUFFICIENT_DATA,
            weights_used={},
            explanation="Insufficient data.",
        ),
    )

    dataset = prepare_map_points_from_reports([report])
    assert len(dataset.plotted_points) == 1
    pt = dataset.plotted_points[0]
    assert pt.coordinate_source == "exif"
    assert pt.building_severity_score is None
    assert pt.road_severity_score is None
    assert pt.combined_damage_severity is None
    assert pt.priority_score is None
    assert pt.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA
