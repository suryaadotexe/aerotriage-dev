"""Unit and integration tests for SQLite persistence and simulated Odisha sample seeding."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from config import load_config
from data.sample_odisha import SIMULATED_LOCATIONS, seed_simulated_sample_data
from db.database import (
    EXPECTED_TABLES,
    InvalidRecordError,
    OverwriteProtectionError,
    RecordNotFoundError,
    get_connection,
    get_human_verification,
    get_image_assessment,
    get_latest_relief_priority,
    get_latest_severity_assessment,
    get_location,
    get_location_report,
    get_media_record,
    init_database,
    list_assessments_for_location,
    list_human_verifications,
    list_locations,
    list_media_for_location,
    list_relief_priorities,
    list_severity_assessments,
    reset_database,
    save_damage_severity_assessment,
    save_human_verification,
    save_image_assessment,
    save_location,
    save_media_record,
    save_relief_priority_assessment,
    update_human_verification,
)
from schemas import (
    BoundingBoxDetection,
    BuildingDamageObservation,
    DamageDomain,
    DamageSeverityLevel,
    DamageSeverityScore,
    DataOrigin,
    GeoCoordinate,
    HumanVerificationRecord,
    ImageDamageAssessment,
    ImageQualityAssessment,
    LocationRecord,
    MediaRecord,
    QualityIssue,
    QualityStatus,
    ReliefPriorityScore,
    ReliefPriorityTier,
    RoadDamageObservation,
    VerificationStatus,
)


def _make_location(
    code: str = "ODI-UPL-01",
    origin: DataOrigin = DataOrigin.UPLOADED,
) -> LocationRecord:
    return LocationRecord(
        location_code=code,
        area_name="Uploaded Coastal Ward 1",
        district="Puri",
        coordinates=GeoCoordinate(
            latitude=19.805,
            longitude=85.825,
            source="user_supplied" if origin == DataOrigin.UPLOADED else "simulated_sample",
        ),
        origin=origin,
    )


def _make_media(
    media_id: str = "med-01",
    location_code: str = "ODI-UPL-01",
    filename: str = "img_01.jpg",
    origin: DataOrigin = DataOrigin.UPLOADED,
) -> MediaRecord:
    return MediaRecord(
        media_id=media_id,
        location_code=location_code,
        original_filename=filename,
        preserved_original_path=f"data/uploads/{location_code}/{filename}",
        media_type="image",
        capture_phase="after",
        origin=origin,
    )


def _make_analysable_assessment(
    assessment_id: str = "ass-01",
    media_id: str = "med-01",
    location_code: str = "ODI-UPL-01",
    preserved_path: str = "data/uploads/ODI-UPL-01/img_01.jpg",
    created_at: datetime | None = None,
) -> ImageDamageAssessment:
    return ImageDamageAssessment(
        assessment_id=assessment_id,
        media_id=media_id,
        location_code=location_code,
        quality=ImageQualityAssessment(
            media_id=media_id,
            status=QualityStatus.ANALYSABLE,
            issues=[],
            blur_score=175.0,
            haze_score=0.12,
            width=1920,
            height=1080,
            brightness_score=130.0,
            obstruction_score=0.05,
            requires_human_review=False,
            preserved_original_path=preserved_path,
        ),
        building_damage=BuildingDamageObservation(
            observed=True,
            severity=DamageSeverityLevel.MAJOR,
            confidence=0.87,
            affected_count_estimate=5,
            indicators=["roof_loss"],
            explanation="Severe roof damage observed on multiple structures.",
        ),
        road_damage=RoadDamageObservation(
            observed=True,
            severity=DamageSeverityLevel.MODERATE,
            confidence=0.81,
            blocked_or_impassable=True,
            indicators=["debris_obstruction"],
            explanation="Roadway partially blocked by downed branches and roofing.",
        ),
        detections=[
            BoundingBoxDetection(
                detection_id=f"det-{assessment_id}",
                domain=DamageDomain.BUILDING,
                label="damaged_roof",
                confidence=0.86,
                x_min=50.0,
                y_min=60.0,
                x_max=220.0,
                y_max=190.0,
            )
        ],
        model_name="configured-gemini-model",
        human_review_required=False,
        created_at=created_at or datetime(2026, 11, 20, 8, 0, tzinfo=timezone.utc),
    )


def test_init_database_creates_tables_and_uses_config_path(tmp_path: Path) -> None:
    cfg_db = tmp_path / "custom" / "aerotriage_test.db"
    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path)
    cfg = cfg.model_copy(update={"db_path": cfg_db})

    initialized_path = init_database(config=cfg)
    assert initialized_path == cfg_db
    assert cfg_db.exists()

    with get_connection(cfg_db) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]

    table_names = {r["name"] for r in rows}
    for expected in EXPECTED_TABLES:
        assert expected in table_names
    assert fk_enabled == 1


def test_insert_and_retrieve_locations(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "test.db")
    loc_upl = _make_location("ODI-UPL-01", DataOrigin.UPLOADED)
    loc_no_coords = LocationRecord(
        location_code="ODI-UPL-02",
        area_name="Ward Without Coordinates",
        district="Balasore",
        coordinates=None,
        origin=DataOrigin.UPLOADED,
    )

    save_location(loc_upl, db_file)
    save_location(loc_no_coords, db_file)

    loaded = get_location("ODI-UPL-01", db_file)
    assert loaded is not None
    assert loaded.area_name == "Uploaded Coastal Ward 1"
    assert loaded.coordinates is not None
    assert loaded.coordinates.source == "user_supplied"

    loaded_no_coords = get_location("ODI-UPL-02", db_file)
    assert loaded_no_coords is not None
    assert loaded_no_coords.coordinates is None
    assert len(list_locations(db_file, origin=DataOrigin.UPLOADED)) == 2


def test_insert_media_and_link_multiple_images_to_one_location(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "test.db")
    save_location(_make_location("ODI-UPL-01"), db_file)

    m1 = _make_media("med-01", "ODI-UPL-01", "frame_1.jpg")
    m2 = _make_media("med-02", "ODI-UPL-01", "frame_2.jpg")
    m3 = _make_media("med-03", "ODI-UPL-01", "frame_3.jpg")
    for m in (m1, m2, m3):
        save_media_record(m, db_file)

    retrieved = get_media_record("med-02", db_file)
    assert retrieved is not None
    assert retrieved.preserved_original_path == "data/uploads/ODI-UPL-01/frame_2.jpg"

    linked = list_media_for_location("ODI-UPL-01", db_file)
    assert [m.media_id for m in linked] == ["med-01", "med-02", "med-03"]


def test_save_assessments_over_time_and_location_report(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "test.db")
    save_location(_make_location("ODI-UPL-01"), db_file)
    save_media_record(_make_media("med-01", "ODI-UPL-01", "img_01.jpg"), db_file)

    t1 = datetime(2026, 11, 20, 8, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(hours=2)

    a1 = _make_analysable_assessment("ass-01", "med-01", "ODI-UPL-01", created_at=t1)
    a2 = _make_analysable_assessment("ass-02", "med-01", "ODI-UPL-01", created_at=t2)
    save_image_assessment(a1, db_file)
    save_image_assessment(a2, db_file)

    loaded = get_image_assessment("ass-01", db_file)
    assert loaded is not None
    assert loaded.building_damage is not None
    assert loaded.road_damage is not None
    assert len(loaded.detections) == 1

    history = list_assessments_for_location("ODI-UPL-01", db_file, media_id="med-01")
    assert [a.assessment_id for a in history] == ["ass-01", "ass-02"]

    sev_id_1 = save_damage_severity_assessment(
        "ODI-UPL-01",
        DamageSeverityScore(
            building_severity_score=70.0,
            road_severity_score=50.0,
            combined_damage_severity=61.0,
            analysable_image_count=1,
            uncertain_image_count=0,
            unusable_image_count=0,
            explanation="Initial severity assessment.",
        ),
        db_file,
        assessed_at=t1,
    )
    sev_id_2 = save_damage_severity_assessment(
        "ODI-UPL-01",
        DamageSeverityScore(
            building_severity_score=76.0,
            road_severity_score=54.0,
            combined_damage_severity=66.1,
            analysable_image_count=2,
            uncertain_image_count=0,
            unusable_image_count=0,
            explanation="Follow-up severity assessment.",
        ),
        db_file,
        assessed_at=t2,
    )
    save_relief_priority_assessment(
        "ODI-UPL-01",
        ReliefPriorityScore(
            priority_score=74.0,
            priority_tier=ReliefPriorityTier.HIGH,
            weights_used={"priority_building_weight": 0.45},
            explanation="Initial relief priority.",
        ),
        db_file,
        severity_assessment_id=sev_id_1,
        assessed_at=t1,
    )
    save_relief_priority_assessment(
        "ODI-UPL-01",
        ReliefPriorityScore(
            priority_score=82.0,
            priority_tier=ReliefPriorityTier.CRITICAL,
            weights_used={"priority_building_weight": 0.45},
            explanation="Updated relief priority.",
        ),
        db_file,
        severity_assessment_id=sev_id_2,
        assessed_at=t2,
    )

    assert len(list_severity_assessments("ODI-UPL-01", db_file)) == 2
    assert len(list_relief_priorities("ODI-UPL-01", db_file)) == 2
    latest_sev = get_latest_severity_assessment("ODI-UPL-01", db_file)
    latest_pri = get_latest_relief_priority("ODI-UPL-01", db_file)
    assert latest_sev is not None and latest_sev.combined_damage_severity == 66.1
    assert latest_pri is not None and latest_pri.priority_tier == ReliefPriorityTier.CRITICAL

    report = get_location_report("ODI-UPL-01", db_file)
    assert report is not None
    assert len(report.image_assessments) == 2
    assert report.severity.combined_damage_severity == 66.1
    assert report.relief_priority.priority_score == 82.0


def test_human_verification_save_and_update(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "test.db")
    save_location(_make_location("ODI-UPL-01"), db_file)
    save_media_record(_make_media("med-01", "ODI-UPL-01", "img_01.jpg"), db_file)
    save_image_assessment(_make_analysable_assessment("ass-01", "med-01", "ODI-UPL-01"), db_file)

    ver = HumanVerificationRecord(
        verification_id="ver-01",
        media_id="med-01",
        assessment_id="ass-01",
        location_code="ODI-UPL-01",
        status=VerificationStatus.PENDING_REVIEW,
        reviewer_name="Queue",
        notes="Awaiting analyst review.",
        original_image_path="data/uploads/ODI-UPL-01/img_01.jpg",
    )
    save_human_verification(ver, db_file)

    updated = update_human_verification(
        "ver-01",
        status=VerificationStatus.OVERRIDDEN,
        reviewer_name="Odisha Analyst",
        building_severity_override=DamageSeverityLevel.DESTROYED,
        road_severity_override=DamageSeverityLevel.MAJOR,
        notes="Confirmed collapse on raw original image.",
        db_path=db_file,
    )
    assert updated.status == VerificationStatus.OVERRIDDEN
    assert updated.original_image_path == "data/uploads/ODI-UPL-01/img_01.jpg"

    fetched = get_human_verification("ver-01", db_file)
    assert fetched is not None
    assert fetched.building_severity_override == DamageSeverityLevel.DESTROYED
    assert len(list_human_verifications(db_file, status=VerificationStatus.OVERRIDDEN)) == 1


def test_simulated_sample_seeding_provenance_and_idempotency(tmp_path: Path) -> None:
    db_file = tmp_path / "seeded.db"
    first = seed_simulated_sample_data(db_file)

    assert first.inserted_locations == len(SIMULATED_LOCATIONS)
    assert first.inserted_media > 0
    assert first.inserted_assessments > 0
    assert first.inserted_verifications > 0
    assert first.protected_uploaded_conflicts == []

    # Verify every simulated record carries SIMULATED origin
    locs = list_locations(db_file)
    assert len(locs) == len(SIMULATED_LOCATIONS)
    assert all(loc.origin == DataOrigin.SIMULATED for loc in locs)
    assert list_locations(db_file, origin=DataOrigin.UPLOADED) == []

    for loc in locs:
        if loc.coordinates is not None:
            assert loc.coordinates.source == "simulated_sample"
        for media in list_media_for_location(loc.location_code, db_file):
            assert media.origin == DataOrigin.SIMULATED

    # Second seeding run must be completely idempotent
    second = seed_simulated_sample_data(db_file)
    assert second.inserted_locations == 0
    assert second.inserted_media == 0
    assert second.inserted_assessments == 0
    assert second.inserted_severity_snapshots == 0
    assert second.inserted_priority_snapshots == 0
    assert second.inserted_verifications == 0
    assert len(list_locations(db_file)) == len(SIMULATED_LOCATIONS)


def test_unusable_images_never_receive_fabricated_zero_damage(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "seeded.db")
    seed_simulated_sample_data(db_file)

    # Check simulated unusable image in Puri and Ganjam
    ganjam_report = get_location_report("ODI-SIM-GANJ-04", db_file)
    assert ganjam_report is not None
    assert ganjam_report.severity.combined_damage_severity is None
    assert ganjam_report.severity.unusable_image_count == 1
    assert ganjam_report.relief_priority.priority_score is None
    assert ganjam_report.relief_priority.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA
    assert len(ganjam_report.image_assessments) == 1
    unusable_assessment = ganjam_report.image_assessments[0]
    assert unusable_assessment.quality.status == QualityStatus.UNUSABLE
    assert unusable_assessment.building_damage is None
    assert unusable_assessment.road_damage is None
    assert unusable_assessment.human_review_required is True
    assert unusable_assessment.assessment_skipped_reason is not None

    # Confirm SQLite table constraint also blocks 0 severity when no evaluable images exist
    with get_connection(db_file) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO damage_severity_assessments (
                    severity_assessment_id, location_code, building_severity_score,
                    road_severity_score, combined_damage_severity,
                    analysable_image_count, uncertain_image_count, unusable_image_count,
                    explanation, origin, assessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "bad_sev_01",
                    "ODI-SIM-GANJ-04",
                    0.0,
                    0.0,
                    0.0,
                    0,
                    0,
                    1,
                    "Invalid zero score on unusable imagery",
                    "simulated",
                    datetime.now(timezone.utc).isoformat(),
                ),
            )


def test_foreign_key_integrity_and_missing_invalid_records(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "fk_test.db")

    # Missing records return None cleanly
    assert get_location("MISSING-LOC", db_file) is None
    assert get_media_record("MISSING-MED", db_file) is None
    assert get_image_assessment("MISSING-ASS", db_file) is None
    assert get_location_report("MISSING-LOC", db_file) is None
    assert get_human_verification("MISSING-VER", db_file) is None

    # Empty identifiers raise InvalidRecordError
    with pytest.raises(InvalidRecordError):
        get_location("   ", db_file)

    # Missing foreign key parents raise RecordNotFoundError
    with pytest.raises(RecordNotFoundError):
        save_media_record(_make_media("med-orphan", "NON-EXISTENT"), db_file)

    with pytest.raises(RecordNotFoundError):
        save_image_assessment(
            _make_analysable_assessment("ass-orphan", "med-missing", "NON-EXISTENT"),
            db_file,
        )

    with pytest.raises(RecordNotFoundError):
        update_human_verification(
            "ver-missing",
            status=VerificationStatus.APPROVED,
            reviewer_name="Analyst",
            db_path=db_file,
        )

    # Direct SQLite foreign key check rejects orphan inserts
    with get_connection(db_file) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO media_records (
                    media_id, location_code, original_filename, preserved_original_path,
                    media_type, source_video_path, capture_phase, origin, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "raw-orphan",
                    "MISSING-LOC",
                    "a.jpg",
                    "data/uploads/a.jpg",
                    "image",
                    None,
                    "after",
                    "uploaded",
                    datetime.now(timezone.utc).isoformat(),
                ),
            )


def test_overwrite_protection_and_deliberate_reset(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "protect.db")

    # Save an UPLOADED record sharing a code with a simulated location
    colliding_code = SIMULATED_LOCATIONS[0].location_code
    uploaded_loc = _make_location(colliding_code, origin=DataOrigin.UPLOADED)
    save_location(uploaded_loc, db_file)
    save_media_record(_make_media("upl-med-1", colliding_code, "real.jpg", DataOrigin.UPLOADED), db_file)

    # Duplicate location save without allow_update raises OverwriteProtectionError
    with pytest.raises(OverwriteProtectionError):
        save_location(uploaded_loc, db_file)

    # Attempting to overwrite UPLOADED origin with SIMULATED raises OverwriteProtectionError
    with pytest.raises(OverwriteProtectionError):
        save_location(SIMULATED_LOCATIONS[0], db_file, allow_update=True)

    # Attempting to overwrite preserved media record raises OverwriteProtectionError
    with pytest.raises(OverwriteProtectionError):
        save_media_record(
            _make_media("upl-med-1", colliding_code, "tampered.jpg", DataOrigin.UPLOADED),
            db_file,
        )

    # Seeding simulated data must NOT overwrite the uploaded location
    summary = seed_simulated_sample_data(db_file)
    assert f"location:{colliding_code}" in summary.protected_uploaded_conflicts
    kept = get_location(colliding_code, db_file)
    assert kept is not None
    assert kept.origin == DataOrigin.UPLOADED
    assert kept.area_name == "Uploaded Coastal Ward 1"

    # Reset blocked unless confirm_reset=True
    with pytest.raises(ValueError, match="confirm_reset=True"):
        reset_database(db_file)
    assert get_location(colliding_code, db_file) is not None

    reset_database(db_file, confirm_reset=True)
    assert list_locations(db_file) == []
