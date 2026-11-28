"""Unit tests for AeroTriage Odisha foundation configuration and Pydantic schemas."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from config import ScoringWeightsConfig, load_config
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
    QualityIssue,
    QualityStatus,
    ReliefPriorityScore,
    ReliefPriorityTier,
    RoadDamageObservation,
    VerificationStatus,
)


def _sample_quality(status: QualityStatus) -> ImageQualityAssessment:
    issues = [QualityIssue.BLUR, QualityIssue.HAZE] if status != QualityStatus.ANALYSABLE else []
    return ImageQualityAssessment(
        media_id="media-001",
        status=status,
        issues=issues,
        blur_score=18.5 if status == QualityStatus.UNUSABLE else 145.0,
        haze_score=0.75 if status == QualityStatus.UNUSABLE else 0.15,
        width=1280,
        height=720,
        brightness_score=120.0,
        obstruction_score=0.1,
        preserved_original_path="data/uploads/raw_001.jpg",
    )


def test_load_config_reads_env_vars_without_hardcoded_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=test-gemini-key",
                "GEMINI_MODEL=gemini-neon-experimental",
                "ROBOFLOW_API_KEY=test-rf-key",
                "ROBOFLOW_MODEL_ID=odisha-damage/v1",
            ]
        ),
        encoding="utf-8",
    )
    for var in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "ROBOFLOW_API_KEY",
        "ROBOFLOW_MODEL_ID",
        "AEROTRIAGE_DB_PATH",
        "AEROTRIAGE_UPLOADS_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = load_config(env_file=env_file, base_dir=tmp_path)

    assert cfg.gemini_api_key == "test-gemini-key"
    assert cfg.gemini_model == "gemini-neon-experimental"
    assert cfg.roboflow_api_key == "test-rf-key"
    assert cfg.roboflow_model_id == "odisha-damage/v1"
    assert cfg.has_gemini_api_key is True
    assert cfg.has_gemini_model is True
    assert cfg.has_roboflow_credentials is True
    assert cfg.scoring_weights.is_scientifically_validated is False


def test_default_config_has_no_hardcoded_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "ROBOFLOW_API_KEY",
        "ROBOFLOW_MODEL_ID",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path)

    assert cfg.gemini_api_key == ""
    assert cfg.gemini_model == ""
    assert cfg.roboflow_api_key == ""
    assert cfg.roboflow_model_id == ""
    assert cfg.has_gemini_api_key is False
    assert cfg.has_roboflow_credentials is False


def test_mvp_scope_only_allows_building_and_road_domains() -> None:
    assert {d.value for d in DamageDomain} == {"building", "road"}

    with pytest.raises(ValidationError):
        BoundingBoxDetection(
            detection_id="det-1",
            domain="flood",  # type: ignore[arg-type]
            label="standing_water",
            confidence=0.9,
            x_min=10.0,
            y_min=10.0,
            x_max=50.0,
            y_max=50.0,
        )

    with pytest.raises(ValidationError):
        ScoringWeightsConfig(flood_weight=0.3)  # type: ignore[call-arg]


def test_unusable_image_cannot_carry_damage_observations() -> None:
    unusable_quality = _sample_quality(QualityStatus.UNUSABLE)
    assert unusable_quality.requires_human_review is True

    with pytest.raises(ValidationError, match="never be interpreted as evidence of no damage"):
        ImageDamageAssessment(
            assessment_id="assess-1",
            media_id="media-001",
            location_code="ODI-PURI-01",
            quality=unusable_quality,
            building_damage=BuildingDamageObservation(
                observed=False,
                severity=DamageSeverityLevel.NONE,
                confidence=0.2,
                explanation="Invalid attempt to record no damage on unusable image.",
            ),
            assessment_skipped_reason="Severe motion blur and haze.",
            human_review_required=True,
        )


def test_unusable_image_valid_when_damage_withheld_and_flagged() -> None:
    unusable_quality = _sample_quality(QualityStatus.UNUSABLE)
    assessment = ImageDamageAssessment(
        assessment_id="assess-2",
        media_id="media-001",
        location_code="ODI-PURI-01",
        quality=unusable_quality,
        building_damage=None,
        road_damage=None,
        assessment_skipped_reason="Image unusable due to blur and haze; routed to human review.",
        human_review_required=True,
    )

    assert assessment.building_damage is None
    assert assessment.road_damage is None
    assert assessment.human_review_required is True


def test_analysable_assessment_separates_building_and_road_observations() -> None:
    assessment = ImageDamageAssessment(
        assessment_id="assess-3",
        media_id="media-001",
        location_code="ODI-PURI-01",
        quality=_sample_quality(QualityStatus.ANALYSABLE),
        building_damage=BuildingDamageObservation(
            observed=True,
            severity=DamageSeverityLevel.MAJOR,
            confidence=0.88,
            affected_count_estimate=4,
            indicators=["roof_sheeting_missing", "partial_wall_collapse"],
            explanation="Multiple corrugated roofs torn off in coastal settlement.",
        ),
        road_damage=RoadDamageObservation(
            observed=True,
            severity=DamageSeverityLevel.MODERATE,
            confidence=0.81,
            blocked_or_impassable=True,
            indicators=["fallen_trees", "surface_erosion"],
            explanation="Access road partially washed out and blocked by debris.",
        ),
        detections=[
            BoundingBoxDetection(
                detection_id="det-b1",
                domain=DamageDomain.BUILDING,
                label="damaged_roof",
                confidence=0.86,
                x_min=100.0,
                y_min=120.0,
                x_max=260.0,
                y_max=240.0,
            ),
            BoundingBoxDetection(
                detection_id="det-r1",
                domain=DamageDomain.ROAD,
                label="road_debris",
                confidence=0.79,
                x_min=300.0,
                y_min=400.0,
                x_max=600.0,
                y_max=510.0,
            ),
        ],
        model_name="configured-gemini-model",
    )

    assert assessment.building_damage is not None
    assert assessment.road_damage is not None
    assert assessment.road_damage.blocked_or_impassable is True
    assert len(assessment.detections) == 2


def test_scoring_separates_damage_severity_and_relief_priority() -> None:
    with pytest.raises(ValidationError):
        DamageSeverityScore(
            combined_damage_severity=0.0,
            analysable_image_count=0,
            uncertain_image_count=0,
            unusable_image_count=2,
            explanation="Must not compute 0 severity when all images are unusable.",
        )

    severity = DamageSeverityScore(
        building_severity_score=72.0,
        road_severity_score=58.0,
        combined_damage_severity=65.7,
        analysable_image_count=3,
        uncertain_image_count=1,
        unusable_image_count=1,
        explanation="Weighted combination of building (0.55) and road (0.45) severity.",
    )
    priority = ReliefPriorityScore(
        priority_score=78.5,
        priority_tier=ReliefPriorityTier.CRITICAL,
        weights_used={
            "priority_building_weight": 0.45,
            "priority_road_blockage_weight": 0.35,
            "priority_uncertainty_review_weight": 0.20,
        },
        explanation="Elevated by impassable primary access road and major roof loss.",
    )

    assert severity.combined_damage_severity == 65.7
    assert priority.priority_score == 78.5
    assert priority.is_scientifically_validated is False

    with pytest.raises(ValidationError, match="MVP scope"):
        ReliefPriorityScore(
            priority_score=50.0,
            priority_tier=ReliefPriorityTier.MEDIUM,
            weights_used={"flood_depth_weight": 0.5},
            explanation="Invalid flood weight.",
        )


def test_location_report_and_human_verification_models() -> None:
    location = LocationRecord(
        location_code="ODI-SIM-01",
        area_name="Puri Coast Sector A (Simulated)",
        district="Puri",
        coordinates=GeoCoordinate(
            latitude=19.8135,
            longitude=85.8312,
            source="simulated_sample",
        ),
        origin=DataOrigin.SIMULATED,
    )
    report = LocationAssessmentReport(
        location=location,
        severity=DamageSeverityScore(
            building_severity_score=None,
            road_severity_score=None,
            combined_damage_severity=None,
            analysable_image_count=0,
            uncertain_image_count=0,
            unusable_image_count=1,
            explanation="Only unusable imagery available; awaiting human review.",
        ),
        relief_priority=ReliefPriorityScore(
            priority_score=None,
            priority_tier=ReliefPriorityTier.INSUFFICIENT_DATA,
            weights_used={},
            explanation="Insufficient analysable imagery to score relief priority.",
        ),
        image_assessments=[],
    )
    verification = HumanVerificationRecord(
        verification_id="ver-001",
        media_id="media-001",
        assessment_id="assess-2",
        location_code="ODI-SIM-01",
        status=VerificationStatus.OVERRIDDEN,
        reviewer_name="District Reviewer",
        building_severity_override=DamageSeverityLevel.MODERATE,
        road_severity_override=DamageSeverityLevel.MINOR,
        notes="Verified original raw upload.",
        original_image_path="data/uploads/raw_001.jpg",
    )

    assert report.location.origin == DataOrigin.SIMULATED
    assert report.relief_priority.priority_tier == ReliefPriorityTier.INSUFFICIENT_DATA
    assert verification.status == VerificationStatus.OVERRIDDEN
