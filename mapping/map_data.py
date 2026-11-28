"""Read-only map data preparation separating geographic validation from rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from config import AppConfig, MapConfig, load_config
from db.database import (
    get_location_report,
    list_human_verifications,
    list_locations,
    list_media_for_location,
)
from mapping.street_view import StreetViewLinkResult, build_street_view_link, is_valid_lat_lon
from schemas import (
    DataOrigin,
    GeoCoordinate,
    HumanVerificationRecord,
    LocationAssessmentReport,
    MediaRecord,
    ReliefPriorityTier,
    VerificationStatus,
)


class LocationMapPoint(BaseModel):
    """Map-ready representation of a single location with provenance and review state."""

    model_config = ConfigDict(extra="forbid")

    location_code: str
    area_name: str
    district: str
    origin: DataOrigin
    coordinate_valid: bool
    latitude: float | None = None
    longitude: float | None = None
    coordinate_source: str | None = None
    exclusion_reason: str | None = None

    building_severity_score: float | None = None
    road_severity_score: float | None = None
    combined_damage_severity: float | None = None
    priority_score: float | None = None
    priority_tier: ReliefPriorityTier = ReliefPriorityTier.INSUFFICIENT_DATA

    analysable_image_count: int = 0
    uncertain_image_count: int = 0
    unusable_image_count: int = 0
    total_media_count: int = 0

    human_review_status: Literal[
        "verified",
        "pending_review",
        "partially_reviewed",
        "rejected_unusable",
        "no_assessments",
    ] = "no_assessments"
    pending_review_count: int = 0
    verified_count: int = 0

    media_references: list[str] = Field(default_factory=list)
    assessment_references: list[str] = Field(default_factory=list)
    street_view: StreetViewLinkResult


class PreparedMapDataset(BaseModel):
    """Validated plotted vs. excluded location collections ready for Folium rendering."""

    model_config = ConfigDict(extra="forbid")

    plotted_points: list[LocationMapPoint] = Field(default_factory=list)
    excluded_locations: list[LocationMapPoint] = Field(default_factory=list)
    contains_simulated_data: bool = False
    plotted_simulated_count: int = 0
    plotted_uploaded_count: int = 0
    data_warnings: list[str] = Field(default_factory=list)


def _derive_review_summary(
    report: LocationAssessmentReport,
    verifications: list[HumanVerificationRecord],
) -> tuple[
    Literal[
        "verified",
        "pending_review",
        "partially_reviewed",
        "rejected_unusable",
        "no_assessments",
    ],
    int,
    int,
]:
    assessments = report.image_assessments
    if not assessments:
        return "no_assessments", 0, 0

    latest_ver: dict[str, HumanVerificationRecord] = {}
    for rec in sorted(verifications, key=lambda v: (v.reviewed_at, v.verification_id)):
        latest_ver[rec.assessment_id] = rec

    pending = 0
    verified = 0
    rejected = 0
    for item in assessments:
        ver = latest_ver.get(item.assessment_id)
        if ver is not None:
            if ver.status == VerificationStatus.PENDING_REVIEW:
                pending += 1
            elif ver.status in {
                VerificationStatus.APPROVED,
                VerificationStatus.OVERRIDDEN,
            }:
                verified += 1
            elif ver.status == VerificationStatus.REJECTED_UNUSABLE:
                rejected += 1
        elif item.human_review_required:
            pending += 1

    if pending > 0 and verified == 0:
        status = "pending_review"
    elif pending > 0 and verified > 0:
        status = "partially_reviewed"
    elif rejected == len(assessments):
        status = "rejected_unusable"
    elif verified > 0:
        status = "verified"
    else:
        status = "pending_review"

    return status, pending, verified


def _validate_coordinates_for_map(
    coords: GeoCoordinate | None,
) -> tuple[bool, float | None, float | None, str | None, str | None]:
    if coords is None:
        return (
            False,
            None,
            None,
            None,
            "No geographic coordinates supplied; coordinates are never inferred from area name.",
        )
    if not is_valid_lat_lon(coords.latitude, coords.longitude):
        return (
            False,
            None,
            None,
            coords.source,
            f"Invalid coordinates ({coords.latitude}, {coords.longitude}) excluded from map.",
        )
    return True, float(coords.latitude), float(coords.longitude), coords.source, None


def prepare_map_points_from_reports(
    reports: list[LocationAssessmentReport],
    *,
    verifications_by_location: dict[str, list[HumanVerificationRecord]] | None = None,
    media_by_location: dict[str, list[MediaRecord]] | None = None,
    map_config: MapConfig | None = None,
) -> PreparedMapDataset:
    """Convert location reports and verification records into validated map-ready data."""
    cfg = map_config or MapConfig()
    ver_lookup = verifications_by_location or {}
    media_lookup = media_by_location or {}

    plotted: list[LocationMapPoint] = []
    excluded: list[LocationMapPoint] = []
    warnings: list[str] = []

    for report in reports:
        loc = report.location
        valid_coord, lat, lon, coord_src, exclusion_reason = _validate_coordinates_for_map(
            loc.coordinates
        )
        loc_vers = ver_lookup.get(loc.location_code, [])
        loc_media = media_lookup.get(loc.location_code, [])
        review_status, pending_cnt, verified_cnt = _derive_review_summary(
            report, loc_vers
        )

        # Safe references (IDs and original filenames only; never expose OS filesystem paths)
        media_refs = [
            f"{m.media_id} ({m.original_filename})" for m in loc_media
        ] or [a.media_id for a in report.image_assessments]
        assessment_refs = [a.assessment_id for a in report.image_assessments]

        street_view = build_street_view_link(
            loc.coordinates if valid_coord else None,
            origin=loc.origin,
            map_config=cfg,
        )

        point = LocationMapPoint(
            location_code=loc.location_code,
            area_name=loc.area_name,
            district=loc.district,
            origin=loc.origin,
            coordinate_valid=valid_coord,
            latitude=lat,
            longitude=lon,
            coordinate_source=coord_src,
            exclusion_reason=exclusion_reason,
            building_severity_score=report.severity.building_severity_score,
            road_severity_score=report.severity.road_severity_score,
            combined_damage_severity=report.severity.combined_damage_severity,
            priority_score=report.relief_priority.priority_score,
            priority_tier=report.relief_priority.priority_tier,
            analysable_image_count=report.severity.analysable_image_count,
            uncertain_image_count=report.severity.uncertain_image_count,
            unusable_image_count=report.severity.unusable_image_count,
            total_media_count=len(loc_media) or len(report.image_assessments),
            human_review_status=review_status,
            pending_review_count=pending_cnt,
            verified_count=verified_cnt,
            media_references=media_refs,
            assessment_references=assessment_refs,
            street_view=street_view,
        )

        if valid_coord:
            plotted.append(point)
        else:
            excluded.append(point)

    sim_plotted = sum(1 for p in plotted if p.origin == DataOrigin.SIMULATED)
    upl_plotted = sum(1 for p in plotted if p.origin == DataOrigin.UPLOADED)
    contains_sim = any(
        p.origin == DataOrigin.SIMULATED for p in (*plotted, *excluded)
    )

    if sim_plotted > 0:
        warnings.append(
            f"Simulated sample warning: {sim_plotted} plotted location(s) use simulated coordinates and must not be treated as real disaster incidents."
        )
    if excluded:
        warnings.append(
            f"{len(excluded)} location(s) excluded from map markers due to missing or invalid coordinates; retained in non-map location summary."
        )

    return PreparedMapDataset(
        plotted_points=plotted,
        excluded_locations=excluded,
        contains_simulated_data=contains_sim,
        plotted_simulated_count=sim_plotted,
        plotted_uploaded_count=upl_plotted,
        data_warnings=warnings,
    )


def prepare_map_dataset(
    *,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
    include_simulated: bool = True,
) -> PreparedMapDataset:
    """Read-only SQLite query assembling `PreparedMapDataset` from latest snapshots."""
    cfg = config or load_config()
    target_db = Path(db_path) if db_path is not None else cfg.db_path

    locations = list_locations(target_db, config=cfg)
    if not include_simulated:
        locations = [loc for loc in locations if loc.origin != DataOrigin.SIMULATED]

    reports: list[LocationAssessmentReport] = []
    verifications_by_loc: dict[str, list[HumanVerificationRecord]] = {}
    media_by_loc: dict[str, list[MediaRecord]] = {}

    for loc in locations:
        report = get_location_report(loc.location_code, target_db, config=cfg)
        if report is not None:
            reports.append(report)
        verifications_by_loc[loc.location_code] = list_human_verifications(
            target_db, location_code=loc.location_code, config=cfg
        )
        media_by_loc[loc.location_code] = list_media_for_location(
            loc.location_code, target_db, config=cfg
        )

    return prepare_map_points_from_reports(
        reports,
        verifications_by_location=verifications_by_loc,
        media_by_location=media_by_loc,
        map_config=cfg.map_config,
    )
