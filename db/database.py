"""SQLite persistence layer for AeroTriage Odisha.

Stores location metadata, preserved media references (never image binaries),
image quality assessments, separated building and road damage observations,
damage severity assessments, relief priority assessments, and human verification
records using parameterised SQL queries, foreign-key enforcement, and provenance
protection.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from pydantic import ValidationError

from config import AppConfig, load_config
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
    LocationAssessmentReport,
    LocationRecord,
    MediaRecord,
    QualityIssue,
    QualityStatus,
    ReliefPriorityScore,
    ReliefPriorityTier,
    RoadDamageObservation,
    ScoreExplanation,
    VerificationStatus,
)


class DatabaseError(Exception):
    """Base exception for AeroTriage SQLite persistence operations."""


class RecordNotFoundError(DatabaseError):
    """Raised when a required parent or target record does not exist."""


class OverwriteProtectionError(DatabaseError):
    """Raised when an operation would overwrite protected records or media paths."""


class InvalidRecordError(DatabaseError):
    """Raised when input data violates schema or persistence invariants."""


EXPECTED_TABLES: tuple[str, ...] = (
    "locations",
    "media_records",
    "image_quality_assessments",
    "image_assessments",
    "building_damage_observations",
    "road_damage_observations",
    "bounding_box_detections",
    "damage_severity_assessments",
    "relief_priority_assessments",
    "human_verification_records",
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS locations (
    location_code TEXT PRIMARY KEY,
    area_name TEXT NOT NULL,
    district TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    coordinate_source TEXT CHECK (
        coordinate_source IS NULL
        OR coordinate_source IN ('user_supplied', 'exif', 'simulated_sample')
    ),
    origin TEXT NOT NULL CHECK (origin IN ('uploaded', 'simulated')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media_records (
    media_id TEXT PRIMARY KEY,
    location_code TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    preserved_original_path TEXT NOT NULL,
    media_type TEXT NOT NULL CHECK (media_type IN ('image', 'video_frame', 'video')),
    source_video_path TEXT,
    frame_timestamp_seconds REAL CHECK (
        frame_timestamp_seconds IS NULL OR frame_timestamp_seconds >= 0.0
    ),
    capture_timestamp TEXT,
    capture_phase TEXT NOT NULL CHECK (capture_phase IN ('before', 'after')),
    origin TEXT NOT NULL CHECK (origin IN ('uploaded', 'simulated')),
    created_at TEXT NOT NULL,
    FOREIGN KEY (location_code) REFERENCES locations(location_code) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS image_quality_assessments (
    quality_id TEXT PRIMARY KEY,
    media_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('analysable', 'uncertain', 'unusable')),
    issues_json TEXT NOT NULL,
    blur_score REAL NOT NULL CHECK (blur_score >= 0.0),
    haze_score REAL NOT NULL CHECK (haze_score >= 0.0 AND haze_score <= 1.0),
    width INTEGER NOT NULL CHECK (width >= 0),
    height INTEGER NOT NULL CHECK (height >= 0),
    brightness_score REAL NOT NULL CHECK (brightness_score >= 0.0 AND brightness_score <= 255.0),
    contrast_score REAL CHECK (contrast_score IS NULL OR contrast_score >= 0.0),
    obstruction_score REAL NOT NULL CHECK (obstruction_score >= 0.0 AND obstruction_score <= 1.0),
    requires_human_review INTEGER NOT NULL CHECK (requires_human_review IN (0, 1)),
    unusable_reason TEXT,
    preserved_original_path TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    assessed_at TEXT NOT NULL,
    CHECK (status = 'unusable' OR (width > 0 AND height > 0)),
    FOREIGN KEY (media_id) REFERENCES media_records(media_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS image_assessments (
    assessment_id TEXT PRIMARY KEY,
    media_id TEXT NOT NULL,
    location_code TEXT NOT NULL,
    quality_id TEXT NOT NULL,
    model_name TEXT,
    assessment_status TEXT NOT NULL DEFAULT 'completed' CHECK (
        assessment_status IN ('completed', 'skipped_unusable', 'failed')
    ),
    assessment_skipped_reason TEXT,
    human_review_required INTEGER NOT NULL CHECK (human_review_required IN (0, 1)),
    human_review_reasons_json TEXT NOT NULL DEFAULT '[]',
    has_model_conflict INTEGER NOT NULL DEFAULT 0 CHECK (has_model_conflict IN (0, 1)),
    limitations TEXT NOT NULL DEFAULT '',
    evidence_summary TEXT NOT NULL DEFAULT '',
    error_message TEXT,
    origin TEXT NOT NULL CHECK (origin IN ('uploaded', 'simulated')),
    created_at TEXT NOT NULL,
    FOREIGN KEY (media_id) REFERENCES media_records(media_id) ON DELETE RESTRICT,
    FOREIGN KEY (location_code) REFERENCES locations(location_code) ON DELETE RESTRICT,
    FOREIGN KEY (quality_id) REFERENCES image_quality_assessments(quality_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS building_damage_observations (
    observation_id TEXT PRIMARY KEY,
    assessment_id TEXT NOT NULL UNIQUE,
    media_id TEXT NOT NULL,
    location_code TEXT NOT NULL,
    observed INTEGER NOT NULL CHECK (observed IN (0, 1)),
    observation_status TEXT CHECK (
        observation_status IS NULL OR observation_status IN ('observed', 'not_observed', 'uncertain')
    ),
    severity TEXT NOT NULL CHECK (severity IN ('none', 'minor', 'moderate', 'major', 'destroyed')),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    affected_count_estimate INTEGER CHECK (affected_count_estimate IS NULL OR affected_count_estimate >= 0),
    indicators_json TEXT NOT NULL,
    explanation TEXT NOT NULL,
    uncertainty_notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (assessment_id) REFERENCES image_assessments(assessment_id) ON DELETE CASCADE,
    FOREIGN KEY (media_id) REFERENCES media_records(media_id) ON DELETE RESTRICT,
    FOREIGN KEY (location_code) REFERENCES locations(location_code) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS road_damage_observations (
    observation_id TEXT PRIMARY KEY,
    assessment_id TEXT NOT NULL UNIQUE,
    media_id TEXT NOT NULL,
    location_code TEXT NOT NULL,
    observed INTEGER NOT NULL CHECK (observed IN (0, 1)),
    observation_status TEXT CHECK (
        observation_status IS NULL OR observation_status IN ('observed', 'not_observed', 'uncertain')
    ),
    severity TEXT NOT NULL CHECK (severity IN ('none', 'minor', 'moderate', 'major', 'destroyed')),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    blocked_or_impassable INTEGER NOT NULL CHECK (blocked_or_impassable IN (0, 1)),
    indicators_json TEXT NOT NULL,
    explanation TEXT NOT NULL,
    uncertainty_notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (assessment_id) REFERENCES image_assessments(assessment_id) ON DELETE CASCADE,
    FOREIGN KEY (media_id) REFERENCES media_records(media_id) ON DELETE RESTRICT,
    FOREIGN KEY (location_code) REFERENCES locations(location_code) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS bounding_box_detections (
    detection_id TEXT PRIMARY KEY,
    assessment_id TEXT NOT NULL,
    domain TEXT NOT NULL CHECK (domain IN ('building', 'road')),
    label TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    x_min REAL NOT NULL CHECK (x_min >= 0.0),
    y_min REAL NOT NULL CHECK (y_min >= 0.0),
    x_max REAL NOT NULL CHECK (x_max >= x_min),
    y_max REAL NOT NULL CHECK (y_max >= y_min),
    provider TEXT NOT NULL,
    FOREIGN KEY (assessment_id) REFERENCES image_assessments(assessment_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS damage_severity_assessments (
    severity_assessment_id TEXT PRIMARY KEY,
    location_code TEXT NOT NULL,
    building_severity_score REAL CHECK (
        building_severity_score IS NULL
        OR (building_severity_score >= 0.0 AND building_severity_score <= 100.0)
    ),
    road_severity_score REAL CHECK (
        road_severity_score IS NULL
        OR (road_severity_score >= 0.0 AND road_severity_score <= 100.0)
    ),
    combined_damage_severity REAL CHECK (
        combined_damage_severity IS NULL
        OR (combined_damage_severity >= 0.0 AND combined_damage_severity <= 100.0)
    ),
    analysable_image_count INTEGER NOT NULL CHECK (analysable_image_count >= 0),
    uncertain_image_count INTEGER NOT NULL CHECK (uncertain_image_count >= 0),
    unusable_image_count INTEGER NOT NULL CHECK (unusable_image_count >= 0),
    explanation TEXT NOT NULL,
    structured_explanation_json TEXT,
    origin TEXT NOT NULL CHECK (origin IN ('uploaded', 'simulated')),
    assessed_at TEXT NOT NULL,
    CHECK (
        (analysable_image_count + uncertain_image_count > 0)
        OR (combined_damage_severity IS NULL)
    ),
    FOREIGN KEY (location_code) REFERENCES locations(location_code) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS relief_priority_assessments (
    priority_assessment_id TEXT PRIMARY KEY,
    location_code TEXT NOT NULL,
    severity_assessment_id TEXT,
    priority_score REAL CHECK (
        priority_score IS NULL
        OR (priority_score >= 0.0 AND priority_score <= 100.0)
    ),
    priority_tier TEXT NOT NULL CHECK (
        priority_tier IN ('critical', 'high', 'medium', 'low', 'insufficient_data')
    ),
    weights_used_json TEXT NOT NULL,
    is_scientifically_validated INTEGER NOT NULL CHECK (is_scientifically_validated = 0),
    disclaimer TEXT NOT NULL,
    explanation TEXT NOT NULL,
    structured_explanation_json TEXT,
    origin TEXT NOT NULL CHECK (origin IN ('uploaded', 'simulated')),
    assessed_at TEXT NOT NULL,
    CHECK (
        (priority_score IS NULL AND priority_tier = 'insufficient_data')
        OR (priority_score IS NOT NULL AND priority_tier != 'insufficient_data')
    ),
    FOREIGN KEY (location_code) REFERENCES locations(location_code) ON DELETE RESTRICT,
    FOREIGN KEY (severity_assessment_id) REFERENCES damage_severity_assessments(severity_assessment_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS human_verification_records (
    verification_id TEXT PRIMARY KEY,
    media_id TEXT NOT NULL,
    assessment_id TEXT NOT NULL,
    location_code TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('pending_review', 'approved', 'overridden', 'rejected_unusable')
    ),
    reviewer_name TEXT NOT NULL,
    building_severity_override TEXT CHECK (
        building_severity_override IS NULL
        OR building_severity_override IN ('none', 'minor', 'moderate', 'major', 'destroyed')
    ),
    road_severity_override TEXT CHECK (
        road_severity_override IS NULL
        OR road_severity_override IN ('none', 'minor', 'moderate', 'major', 'destroyed')
    ),
    notes TEXT NOT NULL DEFAULT '',
    original_image_path TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('uploaded', 'simulated')),
    reviewed_at TEXT NOT NULL,
    FOREIGN KEY (media_id) REFERENCES media_records(media_id) ON DELETE RESTRICT,
    FOREIGN KEY (assessment_id) REFERENCES image_assessments(assessment_id) ON DELETE RESTRICT,
    FOREIGN KEY (location_code) REFERENCES locations(location_code) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_locations_origin ON locations(origin);
CREATE INDEX IF NOT EXISTS idx_media_location ON media_records(location_code);
CREATE INDEX IF NOT EXISTS idx_media_origin ON media_records(origin);
CREATE INDEX IF NOT EXISTS idx_quality_media ON image_quality_assessments(media_id, assessed_at);
CREATE INDEX IF NOT EXISTS idx_assessments_location ON image_assessments(location_code, created_at);
CREATE INDEX IF NOT EXISTS idx_assessments_media ON image_assessments(media_id, created_at);
CREATE INDEX IF NOT EXISTS idx_building_obs_location ON building_damage_observations(location_code);
CREATE INDEX IF NOT EXISTS idx_road_obs_location ON road_damage_observations(location_code);
CREATE INDEX IF NOT EXISTS idx_severity_location ON damage_severity_assessments(location_code, assessed_at);
CREATE INDEX IF NOT EXISTS idx_priority_location ON relief_priority_assessments(location_code, assessed_at);
CREATE INDEX IF NOT EXISTS idx_verification_location_status ON human_verification_records(location_code, status);
CREATE INDEX IF NOT EXISTS idx_verification_media ON human_verification_records(media_id, reviewed_at);
"""


def _resolve_db_path(
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> Path:
    if db_path is not None:
        return Path(db_path)
    cfg = config or load_config()
    return cfg.db_path


def _to_iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _from_iso_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


@contextmanager
def get_connection(
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys enabled and automatic transaction handling."""
    resolved = _resolve_db_path(db_path=db_path, config=config)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_additive_columns(conn: sqlite3.Connection) -> None:
    """Safely add additive Step 3 columns if opening an older Step 2 database."""
    additive_columns: dict[str, tuple[tuple[str, str], ...]] = {
        "media_records": (
            ("frame_timestamp_seconds", "REAL"),
            ("capture_timestamp", "TEXT"),
        ),
        "image_quality_assessments": (
            ("contrast_score", "REAL"),
            ("unusable_reason", "TEXT"),
        ),
        "image_assessments": (
            ("assessment_status", "TEXT NOT NULL DEFAULT 'completed'"),
            ("human_review_reasons_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("has_model_conflict", "INTEGER NOT NULL DEFAULT 0"),
            ("limitations", "TEXT NOT NULL DEFAULT ''"),
            ("evidence_summary", "TEXT NOT NULL DEFAULT ''"),
        ),
        "building_damage_observations": (
            ("observation_status", "TEXT"),
            ("uncertainty_notes", "TEXT NOT NULL DEFAULT ''"),
        ),
        "road_damage_observations": (
            ("observation_status", "TEXT"),
            ("uncertainty_notes", "TEXT NOT NULL DEFAULT ''"),
        ),
        "damage_severity_assessments": (
            ("structured_explanation_json", "TEXT"),
        ),
        "relief_priority_assessments": (
            ("structured_explanation_json", "TEXT"),
        ),
    }
    for table_name, cols in additive_columns.items():
        existing = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table_name});").fetchall()
        }
        for col_name, col_type in cols:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type};")


def init_database(
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> Path:
    """Create the SQLite database file, tables, constraints, and indexes if absent."""
    resolved = _resolve_db_path(db_path=db_path, config=config)
    with get_connection(resolved) as conn:
        conn.executescript(_SCHEMA_SQL)
        _ensure_additive_columns(conn)
    return resolved


def reset_database(
    db_path: Path | str | None = None,
    *,
    confirm_reset: bool = False,
    config: AppConfig | None = None,
) -> Path:
    """Explicitly drop and recreate all AeroTriage tables.

    Requires `confirm_reset=True` so callers cannot wipe stored records by accident.
    """
    if not confirm_reset:
        raise ValueError(
            "Database reset blocked: pass confirm_reset=True to confirm destructive reset."
        )
    resolved = _resolve_db_path(db_path=db_path, config=config)
    drop_order = (
        "human_verification_records",
        "relief_priority_assessments",
        "damage_severity_assessments",
        "bounding_box_detections",
        "road_damage_observations",
        "building_damage_observations",
        "image_assessments",
        "image_quality_assessments",
        "media_records",
        "locations",
    )
    with get_connection(resolved) as conn:
        for table_name in drop_order:
            conn.execute(f"DROP TABLE IF EXISTS {table_name};")
        conn.executescript(_SCHEMA_SQL)
    return resolved


def _row_to_location(row: sqlite3.Row) -> LocationRecord:
    coords: GeoCoordinate | None = None
    if row["latitude"] is not None and row["longitude"] is not None:
        coords = GeoCoordinate(
            latitude=row["latitude"],
            longitude=row["longitude"],
            source=row["coordinate_source"],
        )
    return LocationRecord(
        location_code=row["location_code"],
        area_name=row["area_name"],
        district=row["district"],
        coordinates=coords,
        origin=DataOrigin(row["origin"]),
        created_at=_from_iso_utc(row["created_at"]),
    )


def _row_to_media(row: sqlite3.Row) -> MediaRecord:
    keys = row.keys()
    raw_cap_ts = row["capture_timestamp"] if "capture_timestamp" in keys else None
    frame_ts = (
        row["frame_timestamp_seconds"] if "frame_timestamp_seconds" in keys else None
    )
    return MediaRecord(
        media_id=row["media_id"],
        location_code=row["location_code"],
        original_filename=row["original_filename"],
        preserved_original_path=row["preserved_original_path"],
        media_type=row["media_type"],
        source_video_path=row["source_video_path"],
        frame_timestamp_seconds=frame_ts,
        capture_timestamp=_from_iso_utc(raw_cap_ts) if raw_cap_ts else None,
        capture_phase=row["capture_phase"],
        origin=DataOrigin(row["origin"]),
        created_at=_from_iso_utc(row["created_at"]),
    )


def save_location(
    location: LocationRecord,
    db_path: Path | str | None = None,
    *,
    allow_update: bool = False,
    config: AppConfig | None = None,
) -> LocationRecord:
    """Insert a location record, or explicitly update it while protecting provenance."""
    try:
        validated = LocationRecord.model_validate(location)
    except ValidationError as exc:
        raise InvalidRecordError(f"Invalid location record: {exc}") from exc

    lat = validated.coordinates.latitude if validated.coordinates else None
    lon = validated.coordinates.longitude if validated.coordinates else None
    coord_src = validated.coordinates.source if validated.coordinates else None

    with get_connection(db_path, config=config) as conn:
        existing = conn.execute(
            "SELECT * FROM locations WHERE location_code = ?",
            (validated.location_code,),
        ).fetchone()

        if existing is not None:
            if not allow_update:
                raise OverwriteProtectionError(
                    f"Location '{validated.location_code}' already exists; "
                    "pass allow_update=True to update explicitly."
                )
            existing_origin = DataOrigin(existing["origin"])
            if existing_origin != validated.origin:
                raise OverwriteProtectionError(
                    f"Cannot overwrite location '{validated.location_code}' "
                    f"origin '{existing_origin.value}' with '{validated.origin.value}'."
                )
            conn.execute(
                """
                UPDATE locations
                SET area_name = ?, district = ?, latitude = ?, longitude = ?, coordinate_source = ?
                WHERE location_code = ?
                """,
                (
                    validated.area_name,
                    validated.district,
                    lat,
                    lon,
                    coord_src,
                    validated.location_code,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO locations (
                    location_code, area_name, district, latitude, longitude,
                    coordinate_source, origin, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    validated.location_code,
                    validated.area_name,
                    validated.district,
                    lat,
                    lon,
                    coord_src,
                    validated.origin.value,
                    _to_iso_utc(validated.created_at),
                ),
            )
    return validated


def get_location(
    location_code: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> LocationRecord | None:
    """Return a LocationRecord by code, or None if not found."""
    if not location_code or not location_code.strip():
        raise InvalidRecordError("location_code must not be empty.")
    with get_connection(db_path, config=config) as conn:
        row = conn.execute(
            "SELECT * FROM locations WHERE location_code = ?",
            (location_code,),
        ).fetchone()
    return _row_to_location(row) if row is not None else None


def list_locations(
    db_path: Path | str | None = None,
    *,
    origin: DataOrigin | None = None,
    config: AppConfig | None = None,
) -> list[LocationRecord]:
    """List locations ordered by creation time, optionally filtered by provenance."""
    with get_connection(db_path, config=config) as conn:
        if origin is not None:
            rows = conn.execute(
                "SELECT * FROM locations WHERE origin = ? ORDER BY created_at ASC, location_code ASC",
                (origin.value,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM locations ORDER BY created_at ASC, location_code ASC"
            ).fetchall()
    return [_row_to_location(row) for row in rows]


def save_media_record(
    media: MediaRecord,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> MediaRecord:
    """Persist media metadata while preventing overwriting existing original media references."""
    try:
        validated = MediaRecord.model_validate(media)
    except ValidationError as exc:
        raise InvalidRecordError(f"Invalid media record: {exc}") from exc

    with get_connection(db_path, config=config) as conn:
        loc_row = conn.execute(
            "SELECT origin FROM locations WHERE location_code = ?",
            (validated.location_code,),
        ).fetchone()
        if loc_row is None:
            raise RecordNotFoundError(
                f"Location '{validated.location_code}' does not exist."
            )

        existing = conn.execute(
            "SELECT * FROM media_records WHERE media_id = ?",
            (validated.media_id,),
        ).fetchone()
        if existing is not None:
            raise OverwriteProtectionError(
                f"Media '{validated.media_id}' already exists; original media references "
                "cannot be overwritten."
            )

        if DataOrigin(loc_row["origin"]) != validated.origin:
            raise InvalidRecordError(
                f"Media origin '{validated.origin.value}' does not match location "
                f"'{validated.location_code}' origin '{loc_row['origin']}'."
            )

        conn.execute(
            """
            INSERT INTO media_records (
                media_id, location_code, original_filename, preserved_original_path,
                media_type, source_video_path, frame_timestamp_seconds, capture_timestamp,
                capture_phase, origin, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                validated.media_id,
                validated.location_code,
                validated.original_filename,
                validated.preserved_original_path,
                validated.media_type,
                validated.source_video_path,
                validated.frame_timestamp_seconds,
                (
                    _to_iso_utc(validated.capture_timestamp)
                    if validated.capture_timestamp is not None
                    else None
                ),
                validated.capture_phase,
                validated.origin.value,
                _to_iso_utc(validated.created_at),
            ),
        )
    return validated


def get_media_record(
    media_id: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> MediaRecord | None:
    """Return a MediaRecord by media_id, or None if not found."""
    if not media_id or not media_id.strip():
        raise InvalidRecordError("media_id must not be empty.")
    with get_connection(db_path, config=config) as conn:
        row = conn.execute(
            "SELECT * FROM media_records WHERE media_id = ?",
            (media_id,),
        ).fetchone()
    return _row_to_media(row) if row is not None else None


def list_media_for_location(
    location_code: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> list[MediaRecord]:
    """List all media assets linked to a location."""
    if not location_code or not location_code.strip():
        raise InvalidRecordError("location_code must not be empty.")
    with get_connection(db_path, config=config) as conn:
        rows = conn.execute(
            "SELECT * FROM media_records WHERE location_code = ? ORDER BY created_at ASC, media_id ASC",
            (location_code,),
        ).fetchall()
    return [_row_to_media(row) for row in rows]


def _row_to_quality(qual_row: sqlite3.Row) -> ImageQualityAssessment:
    keys = qual_row.keys()
    return ImageQualityAssessment(
        media_id=qual_row["media_id"],
        status=QualityStatus(qual_row["status"]),
        issues=[QualityIssue(item) for item in json.loads(qual_row["issues_json"])],
        blur_score=qual_row["blur_score"],
        haze_score=qual_row["haze_score"],
        width=qual_row["width"],
        height=qual_row["height"],
        brightness_score=qual_row["brightness_score"],
        contrast_score=qual_row["contrast_score"] if "contrast_score" in keys else None,
        obstruction_score=qual_row["obstruction_score"],
        requires_human_review=bool(qual_row["requires_human_review"]),
        unusable_reason=qual_row["unusable_reason"] if "unusable_reason" in keys else None,
        preserved_original_path=qual_row["preserved_original_path"],
        notes=qual_row["notes"],
    )


def _insert_quality_row(
    conn: sqlite3.Connection,
    quality: ImageQualityAssessment,
    *,
    quality_id: str,
    assessed_at: str,
) -> None:
    conn.execute(
        """
        INSERT INTO image_quality_assessments (
            quality_id, media_id, status, issues_json, blur_score, haze_score,
            width, height, brightness_score, contrast_score, obstruction_score,
            requires_human_review, unusable_reason, preserved_original_path,
            notes, assessed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            quality_id,
            quality.media_id,
            quality.status.value,
            json.dumps([issue.value for issue in quality.issues]),
            quality.blur_score,
            quality.haze_score,
            quality.width,
            quality.height,
            quality.brightness_score,
            quality.contrast_score,
            quality.obstruction_score,
            int(bool(quality.requires_human_review)),
            quality.unusable_reason,
            quality.preserved_original_path,
            quality.notes,
            assessed_at,
        ),
    )


def save_quality_assessment(
    quality: ImageQualityAssessment,
    db_path: Path | str | None = None,
    *,
    quality_id: str | None = None,
    assessed_at: datetime | None = None,
    config: AppConfig | None = None,
) -> str:
    """Persist a standalone ImageQualityAssessment linked to an existing MediaRecord."""
    try:
        validated = ImageQualityAssessment.model_validate(quality)
    except ValidationError as exc:
        raise InvalidRecordError(f"Invalid image quality assessment: {exc}") from exc

    record_id = quality_id or f"qual_{validated.media_id}_{uuid.uuid4().hex[:8]}"
    timestamp = _to_iso_utc(assessed_at or datetime.now(timezone.utc))

    with get_connection(db_path, config=config) as conn:
        media_row = conn.execute(
            "SELECT preserved_original_path FROM media_records WHERE media_id = ?",
            (validated.media_id,),
        ).fetchone()
        if media_row is None:
            raise RecordNotFoundError(f"Media '{validated.media_id}' does not exist.")
        if media_row["preserved_original_path"] != validated.preserved_original_path:
            raise OverwriteProtectionError(
                "Quality assessment preserved_original_path does not match stored media path."
            )
        existing = conn.execute(
            "SELECT quality_id FROM image_quality_assessments WHERE quality_id = ?",
            (record_id,),
        ).fetchone()
        if existing is not None:
            raise OverwriteProtectionError(
                f"Quality assessment '{record_id}' already exists."
            )
        _insert_quality_row(
            conn, validated, quality_id=record_id, assessed_at=timestamp
        )
    return record_id


def list_quality_assessments(
    media_id: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> list[ImageQualityAssessment]:
    """List chronological image quality assessments for a media record."""
    if not media_id or not media_id.strip():
        raise InvalidRecordError("media_id must not be empty.")
    with get_connection(db_path, config=config) as conn:
        rows = conn.execute(
            """
            SELECT * FROM image_quality_assessments
            WHERE media_id = ?
            ORDER BY assessed_at ASC, quality_id ASC
            """,
            (media_id,),
        ).fetchall()
    return [_row_to_quality(row) for row in rows]


def get_latest_quality_assessment(
    media_id: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> ImageQualityAssessment | None:
    """Return the latest ImageQualityAssessment for a media record, or None."""
    items = list_quality_assessments(media_id, db_path, config=config)
    return items[-1] if items else None


def save_image_assessment(
    assessment: ImageDamageAssessment,
    db_path: Path | str | None = None,
    *,
    origin: DataOrigin | None = None,
    config: AppConfig | None = None,
) -> ImageDamageAssessment:
    """Persist quality assessment, separated building/road observations, and bounding boxes.

    Supports multiple assessments over time for the same media asset while refusing
    to overwrite an existing `assessment_id` or violate unusable-image safeguards.
    """
    try:
        validated = ImageDamageAssessment.model_validate(assessment)
    except ValidationError as exc:
        raise InvalidRecordError(f"Invalid image damage assessment: {exc}") from exc

    if validated.quality.media_id != validated.media_id:
        raise InvalidRecordError(
            "ImageDamageAssessment.quality.media_id must match assessment.media_id."
        )

    with get_connection(db_path, config=config) as conn:
        media_row = conn.execute(
            "SELECT location_code, preserved_original_path, origin FROM media_records WHERE media_id = ?",
            (validated.media_id,),
        ).fetchone()
        if media_row is None:
            raise RecordNotFoundError(f"Media '{validated.media_id}' does not exist.")

        if media_row["location_code"] != validated.location_code:
            raise InvalidRecordError(
                f"Assessment location_code '{validated.location_code}' does not match "
                f"media location_code '{media_row['location_code']}'."
            )

        if media_row["preserved_original_path"] != validated.quality.preserved_original_path:
            raise OverwriteProtectionError(
                "Quality assessment preserved_original_path does not match stored media path."
            )

        existing = conn.execute(
            "SELECT assessment_id FROM image_assessments WHERE assessment_id = ?",
            (validated.assessment_id,),
        ).fetchone()
        if existing is not None:
            raise OverwriteProtectionError(
                f"Assessment '{validated.assessment_id}' already exists."
            )

        media_origin = DataOrigin(media_row["origin"])
        effective_origin = origin or media_origin
        if effective_origin != media_origin:
            raise InvalidRecordError(
                f"Assessment origin '{effective_origin.value}' conflicts with media origin '{media_origin.value}'."
            )

        quality_id = f"qual_{validated.assessment_id}_{uuid.uuid4().hex[:8]}"
        assessed_at = _to_iso_utc(validated.created_at)

        _insert_quality_row(
            conn,
            validated.quality,
            quality_id=quality_id,
            assessed_at=assessed_at,
        )

        conn.execute(
            """
            INSERT INTO image_assessments (
                assessment_id, media_id, location_code, quality_id, model_name,
                assessment_status, assessment_skipped_reason, human_review_required,
                human_review_reasons_json, has_model_conflict, limitations,
                evidence_summary, error_message, origin, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                validated.assessment_id,
                validated.media_id,
                validated.location_code,
                quality_id,
                validated.model_name,
                validated.assessment_status,
                validated.assessment_skipped_reason,
                int(validated.human_review_required),
                json.dumps(validated.human_review_reasons),
                int(validated.has_model_conflict),
                validated.limitations,
                validated.evidence_summary,
                validated.error_message,
                effective_origin.value,
                assessed_at,
            ),
        )

        if validated.building_damage is not None:
            bldg = validated.building_damage
            conn.execute(
                """
                INSERT INTO building_damage_observations (
                    observation_id, assessment_id, media_id, location_code,
                    observed, observation_status, severity, confidence,
                    affected_count_estimate, indicators_json, explanation,
                    uncertainty_notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"bldg_{validated.assessment_id}",
                    validated.assessment_id,
                    validated.media_id,
                    validated.location_code,
                    int(bldg.observed),
                    bldg.observation_status,
                    bldg.severity.value,
                    bldg.confidence,
                    bldg.affected_count_estimate,
                    json.dumps(bldg.indicators),
                    bldg.explanation,
                    bldg.uncertainty_notes,
                    assessed_at,
                ),
            )

        if validated.road_damage is not None:
            road = validated.road_damage
            conn.execute(
                """
                INSERT INTO road_damage_observations (
                    observation_id, assessment_id, media_id, location_code,
                    observed, observation_status, severity, confidence,
                    blocked_or_impassable, indicators_json, explanation,
                    uncertainty_notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"road_{validated.assessment_id}",
                    validated.assessment_id,
                    validated.media_id,
                    validated.location_code,
                    int(road.observed),
                    road.observation_status,
                    road.severity.value,
                    road.confidence,
                    int(road.blocked_or_impassable),
                    json.dumps(road.indicators),
                    road.explanation,
                    road.uncertainty_notes,
                    assessed_at,
                ),
            )

        for det in validated.detections:
            conn.execute(
                """
                INSERT INTO bounding_box_detections (
                    detection_id, assessment_id, domain, label, confidence,
                    x_min, y_min, x_max, y_max, provider
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    det.detection_id,
                    validated.assessment_id,
                    det.domain.value,
                    det.label,
                    det.confidence,
                    det.x_min,
                    det.y_min,
                    det.x_max,
                    det.y_max,
                    det.provider,
                ),
            )

    return validated


def _hydrate_image_assessment(
    conn: sqlite3.Connection, row: sqlite3.Row
) -> ImageDamageAssessment:
    qual_row = conn.execute(
        "SELECT * FROM image_quality_assessments WHERE quality_id = ?",
        (row["quality_id"],),
    ).fetchone()
    if qual_row is None:
        raise RecordNotFoundError(
            f"Missing quality record '{row['quality_id']}' for assessment '{row['assessment_id']}'."
        )

    quality = _row_to_quality(qual_row)

    bldg_row = conn.execute(
        "SELECT * FROM building_damage_observations WHERE assessment_id = ?",
        (row["assessment_id"],),
    ).fetchone()
    building_damage: BuildingDamageObservation | None = None
    if bldg_row is not None:
        bkeys = bldg_row.keys()
        building_damage = BuildingDamageObservation(
            observed=bool(bldg_row["observed"]),
            observation_status=(
                bldg_row["observation_status"] if "observation_status" in bkeys else None
            ),
            severity=DamageSeverityLevel(bldg_row["severity"]),
            confidence=bldg_row["confidence"],
            affected_count_estimate=bldg_row["affected_count_estimate"],
            indicators=json.loads(bldg_row["indicators_json"]),
            explanation=bldg_row["explanation"],
            uncertainty_notes=(
                bldg_row["uncertainty_notes"] if "uncertainty_notes" in bkeys else ""
            ),
        )

    road_row = conn.execute(
        "SELECT * FROM road_damage_observations WHERE assessment_id = ?",
        (row["assessment_id"],),
    ).fetchone()
    road_damage: RoadDamageObservation | None = None
    if road_row is not None:
        rkeys = road_row.keys()
        road_damage = RoadDamageObservation(
            observed=bool(road_row["observed"]),
            observation_status=(
                road_row["observation_status"] if "observation_status" in rkeys else None
            ),
            severity=DamageSeverityLevel(road_row["severity"]),
            confidence=road_row["confidence"],
            blocked_or_impassable=bool(road_row["blocked_or_impassable"]),
            indicators=json.loads(road_row["indicators_json"]),
            explanation=road_row["explanation"],
            uncertainty_notes=(
                road_row["uncertainty_notes"] if "uncertainty_notes" in rkeys else ""
            ),
        )

    det_rows = conn.execute(
        "SELECT * FROM bounding_box_detections WHERE assessment_id = ? ORDER BY detection_id ASC",
        (row["assessment_id"],),
    ).fetchall()
    detections = [
        BoundingBoxDetection(
            detection_id=d["detection_id"],
            domain=DamageDomain(d["domain"]),
            label=d["label"],
            confidence=d["confidence"],
            x_min=d["x_min"],
            y_min=d["y_min"],
            x_max=d["x_max"],
            y_max=d["y_max"],
            provider=d["provider"],
        )
        for d in det_rows
    ]

    rkeys = row.keys()
    return ImageDamageAssessment(
        assessment_id=row["assessment_id"],
        media_id=row["media_id"],
        location_code=row["location_code"],
        quality=quality,
        building_damage=building_damage,
        road_damage=road_damage,
        detections=detections,
        model_name=row["model_name"],
        assessment_status=(
            row["assessment_status"] if "assessment_status" in rkeys else "completed"
        ),
        assessment_skipped_reason=row["assessment_skipped_reason"],
        human_review_required=bool(row["human_review_required"]),
        human_review_reasons=(
            json.loads(row["human_review_reasons_json"])
            if "human_review_reasons_json" in rkeys and row["human_review_reasons_json"]
            else []
        ),
        has_model_conflict=(
            bool(row["has_model_conflict"]) if "has_model_conflict" in rkeys else False
        ),
        limitations=row["limitations"] if "limitations" in rkeys else "",
        evidence_summary=row["evidence_summary"] if "evidence_summary" in rkeys else "",
        error_message=row["error_message"],
        created_at=_from_iso_utc(row["created_at"]),
    )


def get_image_assessment(
    assessment_id: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> ImageDamageAssessment | None:
    """Return a single ImageDamageAssessment by ID, or None if not found."""
    if not assessment_id or not assessment_id.strip():
        raise InvalidRecordError("assessment_id must not be empty.")
    with get_connection(db_path, config=config) as conn:
        row = conn.execute(
            "SELECT * FROM image_assessments WHERE assessment_id = ?",
            (assessment_id,),
        ).fetchone()
        if row is None:
            return None
        return _hydrate_image_assessment(conn, row)


def list_assessments_for_location(
    location_code: str,
    db_path: Path | str | None = None,
    *,
    media_id: str | None = None,
    config: AppConfig | None = None,
) -> list[ImageDamageAssessment]:
    """List image assessments for a location (optionally filtered by media_id) over time."""
    if not location_code or not location_code.strip():
        raise InvalidRecordError("location_code must not be empty.")
    with get_connection(db_path, config=config) as conn:
        if media_id is not None:
            rows = conn.execute(
                """
                SELECT * FROM image_assessments
                WHERE location_code = ? AND media_id = ?
                ORDER BY created_at ASC, assessment_id ASC
                """,
                (location_code, media_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM image_assessments
                WHERE location_code = ?
                ORDER BY created_at ASC, assessment_id ASC
                """,
                (location_code,),
            ).fetchall()
        return [_hydrate_image_assessment(conn, row) for row in rows]


def save_damage_severity_assessment(
    location_code: str,
    severity: DamageSeverityScore,
    db_path: Path | str | None = None,
    *,
    severity_assessment_id: str | None = None,
    assessed_at: datetime | None = None,
    origin: DataOrigin | None = None,
    config: AppConfig | None = None,
) -> str:
    """Persist a location-level DamageSeverityScore (kept separate from relief priority)."""
    try:
        validated = DamageSeverityScore.model_validate(severity)
    except ValidationError as exc:
        raise InvalidRecordError(f"Invalid damage severity score: {exc}") from exc

    record_id = severity_assessment_id or f"sev_{uuid.uuid4().hex[:12]}"
    timestamp = _to_iso_utc(assessed_at or datetime.now(timezone.utc))

    with get_connection(db_path, config=config) as conn:
        loc_row = conn.execute(
            "SELECT origin FROM locations WHERE location_code = ?",
            (location_code,),
        ).fetchone()
        if loc_row is None:
            raise RecordNotFoundError(f"Location '{location_code}' does not exist.")

        existing = conn.execute(
            "SELECT severity_assessment_id FROM damage_severity_assessments WHERE severity_assessment_id = ?",
            (record_id,),
        ).fetchone()
        if existing is not None:
            raise OverwriteProtectionError(
                f"Severity assessment '{record_id}' already exists."
            )

        loc_origin = DataOrigin(loc_row["origin"])
        effective_origin = origin or loc_origin
        if effective_origin != loc_origin:
            raise InvalidRecordError(
                f"Severity origin '{effective_origin.value}' conflicts with location origin '{loc_origin.value}'."
            )

        conn.execute(
            """
            INSERT INTO damage_severity_assessments (
                severity_assessment_id, location_code, building_severity_score,
                road_severity_score, combined_damage_severity,
                analysable_image_count, uncertain_image_count, unusable_image_count,
                explanation, structured_explanation_json, origin, assessed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                location_code,
                validated.building_severity_score,
                validated.road_severity_score,
                validated.combined_damage_severity,
                validated.analysable_image_count,
                validated.uncertain_image_count,
                validated.unusable_image_count,
                validated.explanation,
                (
                    validated.structured_explanation.model_dump_json()
                    if validated.structured_explanation is not None
                    else None
                ),
                effective_origin.value,
                timestamp,
            ),
        )
    return record_id


def list_severity_assessments(
    location_code: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> list[DamageSeverityScore]:
    """List chronological damage severity assessments for a location."""
    if not location_code or not location_code.strip():
        raise InvalidRecordError("location_code must not be empty.")
    with get_connection(db_path, config=config) as conn:
        rows = conn.execute(
            """
            SELECT * FROM damage_severity_assessments
            WHERE location_code = ?
            ORDER BY assessed_at ASC, severity_assessment_id ASC
            """,
            (location_code,),
        ).fetchall()
    results: list[DamageSeverityScore] = []
    for row in rows:
        raw_expl = (
            row["structured_explanation_json"]
            if "structured_explanation_json" in row.keys()
            else None
        )
        results.append(
            DamageSeverityScore(
                building_severity_score=row["building_severity_score"],
                road_severity_score=row["road_severity_score"],
                combined_damage_severity=row["combined_damage_severity"],
                analysable_image_count=row["analysable_image_count"],
                uncertain_image_count=row["uncertain_image_count"],
                unusable_image_count=row["unusable_image_count"],
                explanation=row["explanation"],
                structured_explanation=(
                    ScoreExplanation.model_validate_json(raw_expl)
                    if raw_expl
                    else None
                ),
            )
        )
    return results


def get_latest_severity_assessment(
    location_code: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> DamageSeverityScore | None:
    """Return the most recent DamageSeverityScore for a location, or None."""
    assessments = list_severity_assessments(location_code, db_path, config=config)
    return assessments[-1] if assessments else None


def save_relief_priority_assessment(
    location_code: str,
    priority: ReliefPriorityScore,
    db_path: Path | str | None = None,
    *,
    priority_assessment_id: str | None = None,
    severity_assessment_id: str | None = None,
    assessed_at: datetime | None = None,
    origin: DataOrigin | None = None,
    config: AppConfig | None = None,
) -> str:
    """Persist a location-level ReliefPriorityScore (separate from raw damage severity)."""
    try:
        validated = ReliefPriorityScore.model_validate(priority)
    except ValidationError as exc:
        raise InvalidRecordError(f"Invalid relief priority score: {exc}") from exc

    record_id = priority_assessment_id or f"pri_{uuid.uuid4().hex[:12]}"
    timestamp = _to_iso_utc(assessed_at or datetime.now(timezone.utc))

    with get_connection(db_path, config=config) as conn:
        loc_row = conn.execute(
            "SELECT origin FROM locations WHERE location_code = ?",
            (location_code,),
        ).fetchone()
        if loc_row is None:
            raise RecordNotFoundError(f"Location '{location_code}' does not exist.")

        if severity_assessment_id is not None:
            sev_row = conn.execute(
                "SELECT location_code FROM damage_severity_assessments WHERE severity_assessment_id = ?",
                (severity_assessment_id,),
            ).fetchone()
            if sev_row is None:
                raise RecordNotFoundError(
                    f"Severity assessment '{severity_assessment_id}' does not exist."
                )
            if sev_row["location_code"] != location_code:
                raise InvalidRecordError(
                    "severity_assessment_id belongs to a different location."
                )

        existing = conn.execute(
            "SELECT priority_assessment_id FROM relief_priority_assessments WHERE priority_assessment_id = ?",
            (record_id,),
        ).fetchone()
        if existing is not None:
            raise OverwriteProtectionError(
                f"Relief priority assessment '{record_id}' already exists."
            )

        loc_origin = DataOrigin(loc_row["origin"])
        effective_origin = origin or loc_origin
        if effective_origin != loc_origin:
            raise InvalidRecordError(
                f"Priority origin '{effective_origin.value}' conflicts with location origin '{loc_origin.value}'."
            )

        conn.execute(
            """
            INSERT INTO relief_priority_assessments (
                priority_assessment_id, location_code, severity_assessment_id,
                priority_score, priority_tier, weights_used_json,
                is_scientifically_validated, disclaimer, explanation,
                structured_explanation_json, origin, assessed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                location_code,
                severity_assessment_id,
                validated.priority_score,
                validated.priority_tier.value,
                json.dumps(validated.weights_used),
                int(validated.is_scientifically_validated),
                validated.disclaimer,
                validated.explanation,
                (
                    validated.structured_explanation.model_dump_json()
                    if validated.structured_explanation is not None
                    else None
                ),
                effective_origin.value,
                timestamp,
            ),
        )
    return record_id


def list_relief_priorities(
    location_code: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> list[ReliefPriorityScore]:
    """List chronological relief priority assessments for a location."""
    if not location_code or not location_code.strip():
        raise InvalidRecordError("location_code must not be empty.")
    with get_connection(db_path, config=config) as conn:
        rows = conn.execute(
            """
            SELECT * FROM relief_priority_assessments
            WHERE location_code = ?
            ORDER BY assessed_at ASC, priority_assessment_id ASC
            """,
            (location_code,),
        ).fetchall()
    results: list[ReliefPriorityScore] = []
    for row in rows:
        raw_expl = (
            row["structured_explanation_json"]
            if "structured_explanation_json" in row.keys()
            else None
        )
        results.append(
            ReliefPriorityScore(
                priority_score=row["priority_score"],
                priority_tier=ReliefPriorityTier(row["priority_tier"]),
                weights_used=json.loads(row["weights_used_json"]),
                is_scientifically_validated=False,
                disclaimer=row["disclaimer"],
                explanation=row["explanation"],
                structured_explanation=(
                    ScoreExplanation.model_validate_json(raw_expl)
                    if raw_expl
                    else None
                ),
            )
        )
    return results


def get_latest_relief_priority(
    location_code: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> ReliefPriorityScore | None:
    """Return the most recent ReliefPriorityScore for a location, or None."""
    priorities = list_relief_priorities(location_code, db_path, config=config)
    return priorities[-1] if priorities else None


def _row_to_verification(row: sqlite3.Row) -> HumanVerificationRecord:
    return HumanVerificationRecord(
        verification_id=row["verification_id"],
        media_id=row["media_id"],
        assessment_id=row["assessment_id"],
        location_code=row["location_code"],
        status=VerificationStatus(row["status"]),
        reviewer_name=row["reviewer_name"],
        building_severity_override=(
            DamageSeverityLevel(row["building_severity_override"])
            if row["building_severity_override"] is not None
            else None
        ),
        road_severity_override=(
            DamageSeverityLevel(row["road_severity_override"])
            if row["road_severity_override"] is not None
            else None
        ),
        notes=row["notes"],
        original_image_path=row["original_image_path"],
        reviewed_at=_from_iso_utc(row["reviewed_at"]),
    )


def save_human_verification(
    record: HumanVerificationRecord,
    db_path: Path | str | None = None,
    *,
    origin: DataOrigin | None = None,
    config: AppConfig | None = None,
) -> HumanVerificationRecord:
    """Insert a human verification audit record linked to media, assessment, and location."""
    try:
        validated = HumanVerificationRecord.model_validate(record)
    except ValidationError as exc:
        raise InvalidRecordError(f"Invalid human verification record: {exc}") from exc

    with get_connection(db_path, config=config) as conn:
        media_row = conn.execute(
            "SELECT location_code, preserved_original_path, origin FROM media_records WHERE media_id = ?",
            (validated.media_id,),
        ).fetchone()
        if media_row is None:
            raise RecordNotFoundError(f"Media '{validated.media_id}' does not exist.")

        assess_row = conn.execute(
            "SELECT media_id, location_code FROM image_assessments WHERE assessment_id = ?",
            (validated.assessment_id,),
        ).fetchone()
        if assess_row is None:
            raise RecordNotFoundError(
                f"Assessment '{validated.assessment_id}' does not exist."
            )

        if assess_row["media_id"] != validated.media_id:
            raise InvalidRecordError(
                "Verification media_id does not match assessment media_id."
            )
        if (
            media_row["location_code"] != validated.location_code
            or assess_row["location_code"] != validated.location_code
        ):
            raise InvalidRecordError(
                "Verification location_code does not match media/assessment location_code."
            )
        if media_row["preserved_original_path"] != validated.original_image_path:
            raise OverwriteProtectionError(
                "Verification original_image_path must match preserved media path."
            )

        existing = conn.execute(
            "SELECT verification_id FROM human_verification_records WHERE verification_id = ?",
            (validated.verification_id,),
        ).fetchone()
        if existing is not None:
            raise OverwriteProtectionError(
                f"Verification '{validated.verification_id}' already exists; "
                "use update_human_verification to update review state."
            )

        media_origin = DataOrigin(media_row["origin"])
        effective_origin = origin or media_origin
        if effective_origin != media_origin:
            raise InvalidRecordError(
                f"Verification origin '{effective_origin.value}' conflicts with media origin '{media_origin.value}'."
            )

        conn.execute(
            """
            INSERT INTO human_verification_records (
                verification_id, media_id, assessment_id, location_code,
                status, reviewer_name, building_severity_override,
                road_severity_override, notes, original_image_path,
                origin, reviewed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                validated.verification_id,
                validated.media_id,
                validated.assessment_id,
                validated.location_code,
                validated.status.value,
                validated.reviewer_name,
                (
                    validated.building_severity_override.value
                    if validated.building_severity_override is not None
                    else None
                ),
                (
                    validated.road_severity_override.value
                    if validated.road_severity_override is not None
                    else None
                ),
                validated.notes,
                validated.original_image_path,
                effective_origin.value,
                _to_iso_utc(validated.reviewed_at),
            ),
        )
    return validated


def update_human_verification(
    verification_id: str,
    *,
    status: VerificationStatus,
    reviewer_name: str,
    building_severity_override: DamageSeverityLevel | None = None,
    road_severity_override: DamageSeverityLevel | None = None,
    notes: str = "",
    reviewed_at: datetime | None = None,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> HumanVerificationRecord:
    """Update an existing verification decision while preserving original_image_path and provenance."""
    if not verification_id or not verification_id.strip():
        raise InvalidRecordError("verification_id must not be empty.")
    if not reviewer_name or not reviewer_name.strip():
        raise InvalidRecordError("reviewer_name must not be empty.")

    timestamp = reviewed_at or datetime.now(timezone.utc)
    with get_connection(db_path, config=config) as conn:
        existing = conn.execute(
            "SELECT * FROM human_verification_records WHERE verification_id = ?",
            (verification_id,),
        ).fetchone()
        if existing is None:
            raise RecordNotFoundError(
                f"Human verification record '{verification_id}' does not exist."
            )

        conn.execute(
            """
            UPDATE human_verification_records
            SET status = ?,
                reviewer_name = ?,
                building_severity_override = ?,
                road_severity_override = ?,
                notes = ?,
                reviewed_at = ?
            WHERE verification_id = ?
            """,
            (
                status.value,
                reviewer_name,
                building_severity_override.value if building_severity_override else None,
                road_severity_override.value if road_severity_override else None,
                notes,
                _to_iso_utc(timestamp),
                verification_id,
            ),
        )
        updated = conn.execute(
            "SELECT * FROM human_verification_records WHERE verification_id = ?",
            (verification_id,),
        ).fetchone()
    return _row_to_verification(updated)


def get_human_verification(
    verification_id: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> HumanVerificationRecord | None:
    """Return a HumanVerificationRecord by ID, or None if not found."""
    if not verification_id or not verification_id.strip():
        raise InvalidRecordError("verification_id must not be empty.")
    with get_connection(db_path, config=config) as conn:
        row = conn.execute(
            "SELECT * FROM human_verification_records WHERE verification_id = ?",
            (verification_id,),
        ).fetchone()
    return _row_to_verification(row) if row is not None else None


def list_human_verifications(
    db_path: Path | str | None = None,
    *,
    location_code: str | None = None,
    status: VerificationStatus | None = None,
    config: AppConfig | None = None,
) -> list[HumanVerificationRecord]:
    """List human verification records, optionally filtered by location and/or status."""
    clauses: list[str] = []
    params: list[str] = []
    if location_code is not None:
        clauses.append("location_code = ?")
        params.append(location_code)
    if status is not None:
        clauses.append("status = ?")
        params.append(status.value)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = (
        f"SELECT * FROM human_verification_records {where_sql} "
        "ORDER BY reviewed_at ASC, verification_id ASC"
    )
    with get_connection(db_path, config=config) as conn:
        rows = conn.execute(query, tuple(params)).fetchall()
    return [_row_to_verification(row) for row in rows]


def get_location_report(
    location_code: str,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> LocationAssessmentReport | None:
    """Assemble a LocationAssessmentReport from persisted records, or None if location is missing."""
    location = get_location(location_code, db_path, config=config)
    if location is None:
        return None

    severity = get_latest_severity_assessment(location_code, db_path, config=config)
    if severity is None:
        severity = DamageSeverityScore(
            building_severity_score=None,
            road_severity_score=None,
            combined_damage_severity=None,
            analysable_image_count=0,
            uncertain_image_count=0,
            unusable_image_count=0,
            explanation="No damage severity assessment recorded yet.",
        )

    priority = get_latest_relief_priority(location_code, db_path, config=config)
    if priority is None:
        priority = ReliefPriorityScore(
            priority_score=None,
            priority_tier=ReliefPriorityTier.INSUFFICIENT_DATA,
            weights_used={},
            explanation="No relief priority assessment recorded yet.",
        )

    assessments = list_assessments_for_location(location_code, db_path, config=config)
    return LocationAssessmentReport(
        location=location,
        severity=severity,
        relief_priority=priority,
        image_assessments=assessments,
    )
