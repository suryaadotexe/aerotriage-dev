"""Core Pydantic schemas for AeroTriage Odisha.

Enforces strict MVP scope (building damage and road damage only; flood and
agricultural/crop damage are excluded), image quality safeguards (unusable images
cannot be interpreted as evidence of no damage), and separation between raw
damage severity and location-level relief priority.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class OperatingMode(str, Enum):
    """Supported platform operating modes."""

    FEED_IMAGES = "feed_images_for_report"
    SCAN_LIVE_REPORTS = "scan_live_reports"  # Future extension only


class DamageDomain(str, Enum):
    """Strict MVP damage domains (flood and agriculture explicitly excluded)."""

    BUILDING = "building"
    ROAD = "road"


class QualityStatus(str, Enum):
    """Three-tier image analysability classification."""

    ANALYSABLE = "analysable"
    UNCERTAIN = "uncertain"
    UNUSABLE = "unusable"


class QualityIssue(str, Enum):
    """Image quality issues assessed by the quality safeguard module."""

    BLUR = "blur"
    HAZE = "haze"
    LOW_RESOLUTION = "low_resolution"
    OBSTRUCTION = "obstruction"
    POOR_LIGHTING = "poor_lighting"


class DamageSeverityLevel(str, Enum):
    """Ordinal damage severity scale for building and road observations."""

    NONE = "none"
    MINOR = "minor"
    MODERATE = "moderate"
    MAJOR = "major"
    DESTROYED = "destroyed"


class ReliefPriorityTier(str, Enum):
    """Location-level relief triage tiers (kept separate from raw damage severity)."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INSUFFICIENT_DATA = "insufficient_data"


class VerificationStatus(str, Enum):
    """Human verification workflow state for flagged/reviewed imagery."""

    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    OVERRIDDEN = "overridden"
    REJECTED_UNUSABLE = "rejected_unusable"


class DataOrigin(str, Enum):
    """Provenance tag ensuring simulated sample data is always clearly labelled."""

    UPLOADED = "uploaded"
    SIMULATED = "simulated"


class GeoCoordinate(BaseModel):
    """Geographical coordinate with provenance; coordinates must never be fabricated."""

    model_config = ConfigDict(extra="forbid")

    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    source: Literal["user_supplied", "exif", "simulated_sample"]


class MediaRecord(BaseModel):
    """Metadata for an uploaded or extracted media asset with preserved original path."""

    model_config = ConfigDict(extra="forbid")

    media_id: str = Field(..., min_length=1)
    location_code: str = Field(..., min_length=1)
    original_filename: str = Field(..., min_length=1)
    preserved_original_path: str = Field(..., min_length=1)
    media_type: Literal["image", "video_frame", "video"] = "image"
    source_video_path: str | None = None
    frame_timestamp_seconds: float | None = Field(default=None, ge=0.0)
    capture_timestamp: datetime | None = None
    capture_phase: Literal["before", "after"] = "after"
    origin: DataOrigin = DataOrigin.UPLOADED
    created_at: datetime = Field(default_factory=_utc_now)


class ImageQualityAssessment(BaseModel):
    """Result of Pillow/OpenCV image quality checks."""

    model_config = ConfigDict(extra="forbid")

    media_id: str = Field(..., min_length=1)
    status: QualityStatus
    issues: list[QualityIssue] = Field(default_factory=list)
    blur_score: float = Field(..., ge=0.0)
    haze_score: float = Field(..., ge=0.0, le=1.0)
    width: int = Field(..., ge=0)
    height: int = Field(..., ge=0)
    brightness_score: float = Field(..., ge=0.0, le=255.0)
    contrast_score: float | None = Field(default=None, ge=0.0)
    obstruction_score: float = Field(..., ge=0.0, le=1.0)
    requires_human_review: bool | None = None
    unusable_reason: str | None = None
    preserved_original_path: str = Field(..., min_length=1)
    notes: str = ""

    @model_validator(mode="after")
    def enforce_review_for_non_analysable(self) -> "ImageQualityAssessment":
        if self.width == 0 or self.height == 0:
            if self.status != QualityStatus.UNUSABLE:
                raise ValueError(
                    "Images with zero or unreadable dimensions must be classified as 'unusable'."
                )
            if not self.unusable_reason or not self.unusable_reason.strip():
                raise ValueError(
                    "Unreadable or zero-dimension images must record unusable_reason."
                )

        if self.status == QualityStatus.UNUSABLE:
            if self.requires_human_review is False:
                raise ValueError(
                    "Unusable images must require human review (requires_human_review=True)."
                )
            self.requires_human_review = True
        elif self.status == QualityStatus.UNCERTAIN:
            if self.requires_human_review is False:
                raise ValueError(
                    "Uncertain images must require human review (requires_human_review=True)."
                )
            self.requires_human_review = True
        elif self.requires_human_review is None:
            self.requires_human_review = False
        return self


class BoundingBoxDetection(BaseModel):
    """Roboflow object detection bounding box restricted to MVP damage domains."""

    model_config = ConfigDict(extra="forbid")

    detection_id: str = Field(..., min_length=1)
    domain: DamageDomain
    label: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    x_min: float = Field(..., ge=0.0)
    y_min: float = Field(..., ge=0.0)
    x_max: float = Field(..., ge=0.0)
    y_max: float = Field(..., ge=0.0)
    provider: str = Field(default="roboflow", min_length=1)

    @model_validator(mode="after")
    def validate_box_geometry(self) -> "BoundingBoxDetection":
        if self.x_max < self.x_min:
            raise ValueError("x_max must be >= x_min.")
        if self.y_max < self.y_min:
            raise ValueError("y_max must be >= y_min.")
        return self


class BuildingDamageObservation(BaseModel):
    """Structured building damage observation from multimodal assessment."""

    model_config = ConfigDict(extra="forbid")

    observed: bool
    observation_status: Literal["observed", "not_observed", "uncertain"] | None = None
    severity: DamageSeverityLevel
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_is_calibrated: Literal[False] = False
    affected_count_estimate: int | None = Field(default=None, ge=0)
    indicators: list[str] = Field(default_factory=list)
    explanation: str = Field(..., min_length=1)
    uncertainty_notes: str = ""


class RoadDamageObservation(BaseModel):
    """Structured road damage observation from multimodal assessment."""

    model_config = ConfigDict(extra="forbid")

    observed: bool
    observation_status: Literal["observed", "not_observed", "uncertain"] | None = None
    severity: DamageSeverityLevel
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_is_calibrated: Literal[False] = False
    blocked_or_impassable: bool = False
    indicators: list[str] = Field(default_factory=list)
    explanation: str = Field(..., min_length=1)
    uncertainty_notes: str = ""


class ImageDamageAssessment(BaseModel):
    """Combined quality-gated per-image assessment separating building & road findings."""

    model_config = ConfigDict(extra="forbid")

    assessment_id: str = Field(..., min_length=1)
    media_id: str = Field(..., min_length=1)
    location_code: str = Field(..., min_length=1)
    quality: ImageQualityAssessment
    building_damage: BuildingDamageObservation | None = None
    road_damage: RoadDamageObservation | None = None
    detections: list[BoundingBoxDetection] = Field(default_factory=list)
    model_name: str | None = None
    assessment_status: Literal["completed", "skipped_unusable", "failed"] = "completed"
    assessment_skipped_reason: str | None = None
    human_review_required: bool = False
    human_review_reasons: list[str] = Field(default_factory=list)
    has_model_conflict: bool = False
    limitations: str = ""
    evidence_summary: str = ""
    error_message: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)

    @model_validator(mode="after")
    def enforce_unusable_image_safeguard(self) -> "ImageDamageAssessment":
        if self.quality.status == QualityStatus.UNUSABLE:
            if self.building_damage is not None or self.road_damage is not None:
                raise ValueError(
                    "Unusable images must not carry building or road damage assessments "
                    "and must never be interpreted as evidence of no damage."
                )
            if not self.human_review_required:
                raise ValueError(
                    "Unusable images must set human_review_required=True."
                )
            if not self.assessment_skipped_reason or not self.assessment_skipped_reason.strip():
                raise ValueError(
                    "Unusable images must record assessment_skipped_reason."
                )
            if self.assessment_status == "completed":
                self.assessment_status = "skipped_unusable"
        elif self.quality.status == QualityStatus.UNCERTAIN:
            if not self.human_review_required:
                raise ValueError(
                    "Uncertain images must set human_review_required=True."
                )
        if self.assessment_status == "failed":
            if self.building_damage is not None or self.road_damage is not None:
                raise ValueError(
                    "Failed assessments must not carry fabricated building or road damage observations."
                )
            if not self.human_review_required:
                raise ValueError("Failed assessments must set human_review_required=True.")
            if not self.error_message or not self.error_message.strip():
                raise ValueError("Failed assessments must record error_message.")
        return self


class ScoreExplanation(BaseModel):
    """Structured transparent breakdown for damage severity and relief priority scores."""

    model_config = ConfigDict(extra="forbid")

    score_kind: Literal["damage_severity", "relief_priority"]
    component_values: dict[str, float | None] = Field(default_factory=dict)
    component_weights: dict[str, float] = Field(default_factory=dict)
    weighted_contributions: dict[str, float] = Field(default_factory=dict)
    evidence_counts: dict[str, int] = Field(default_factory=dict)
    quality_counts: dict[str, int] = Field(default_factory=dict)
    human_review_counts: dict[str, int] = Field(default_factory=dict)
    missing_or_excluded_evidence: list[str] = Field(default_factory=list)
    final_score: float | None = Field(default=None, ge=0.0, le=100.0)
    priority_tier: ReliefPriorityTier | None = None
    plain_language_explanation: str = Field(..., min_length=1)


class DamageSeverityScore(BaseModel):
    """Explainable building and road damage severity scores (separate from relief priority)."""

    model_config = ConfigDict(extra="forbid")

    building_severity_score: float | None = Field(default=None, ge=0.0, le=100.0)
    road_severity_score: float | None = Field(default=None, ge=0.0, le=100.0)
    combined_damage_severity: float | None = Field(default=None, ge=0.0, le=100.0)
    analysable_image_count: int = Field(default=0, ge=0)
    uncertain_image_count: int = Field(default=0, ge=0)
    unusable_image_count: int = Field(default=0, ge=0)
    explanation: str = Field(..., min_length=1)
    structured_explanation: ScoreExplanation | None = None

    @model_validator(mode="after")
    def validate_insufficient_imagery(self) -> "DamageSeverityScore":
        evaluable = self.analysable_image_count + self.uncertain_image_count
        if evaluable == 0 and self.combined_damage_severity is not None:
            raise ValueError(
                "combined_damage_severity must be None when there are no analysable or uncertain images."
            )
        return self


class ReliefPriorityScore(BaseModel):
    """Location-level relief triage score kept distinct from raw damage severity."""

    model_config = ConfigDict(extra="forbid")

    priority_score: float | None = Field(default=None, ge=0.0, le=100.0)
    priority_tier: ReliefPriorityTier
    weights_used: dict[str, float] = Field(default_factory=dict)
    is_scientifically_validated: Literal[False] = False
    disclaimer: str = (
        "Prototype decision-support heuristic only; configurable weights are not "
        "scientifically validated and must not replace authorised disaster-management decisions."
    )
    explanation: str = Field(..., min_length=1)
    structured_explanation: ScoreExplanation | None = None

    @model_validator(mode="after")
    def validate_priority_and_mvp_weights(self) -> "ReliefPriorityScore":
        if self.priority_score is None and self.priority_tier != ReliefPriorityTier.INSUFFICIENT_DATA:
            raise ValueError(
                "priority_tier must be 'insufficient_data' when priority_score is None."
            )
        if self.priority_score is not None and self.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA:
            raise ValueError(
                "priority_tier cannot be 'insufficient_data' when priority_score is provided."
            )
        forbidden_terms = ("flood", "crop", "agri", "agriculture")
        for key in self.weights_used:
            lowered = key.lower()
            if any(term in lowered for term in forbidden_terms):
                raise ValueError(
                    f"Weight key '{key}' violates MVP scope (flood/agriculture excluded)."
                )
        return self


class LocationRecord(BaseModel):
    """Affected Odisha location metadata without fabricated coordinates."""

    model_config = ConfigDict(extra="forbid")

    location_code: str = Field(..., min_length=1)
    area_name: str = Field(..., min_length=1)
    district: str = Field(..., min_length=1)
    coordinates: GeoCoordinate | None = None
    origin: DataOrigin = DataOrigin.UPLOADED
    created_at: datetime = Field(default_factory=_utc_now)


class LocationAssessmentReport(BaseModel):
    """Structured location-level report combining quality-gated assessments and scores."""

    model_config = ConfigDict(extra="forbid")

    location: LocationRecord
    severity: DamageSeverityScore
    relief_priority: ReliefPriorityScore
    image_assessments: list[ImageDamageAssessment] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=_utc_now)


class HumanVerificationRecord(BaseModel):
    """Audit record produced in the human verification centre."""

    model_config = ConfigDict(extra="forbid")

    verification_id: str = Field(..., min_length=1)
    media_id: str = Field(..., min_length=1)
    assessment_id: str = Field(..., min_length=1)
    location_code: str = Field(..., min_length=1)
    status: VerificationStatus
    reviewer_name: str = Field(..., min_length=1)
    building_severity_override: DamageSeverityLevel | None = None
    road_severity_override: DamageSeverityLevel | None = None
    notes: str = ""
    original_image_path: str = Field(..., min_length=1)
    reviewed_at: datetime = Field(default_factory=_utc_now)
