"""End-to-end quality-gated AI assessment pipeline for AeroTriage Odisha."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ai.gemini_client import (
    GeminiAssessmentPayload,
    GeminiClient,
    GeminiClientError,
)
from ai.roboflow_client import RoboflowAssessmentResult, RoboflowClient
from config import AppConfig, load_config
from db.database import (
    RecordNotFoundError,
    get_latest_quality_assessment,
    get_media_record,
    save_human_verification,
    save_image_assessment,
    save_quality_assessment,
)
from processing.image_quality import (
    assess_image_quality,
    create_unusable_assessment_placeholder,
)
from schemas import (
    BoundingBoxDetection,
    DamageDomain,
    DamageSeverityLevel,
    DamageSeverityScore,
    HumanVerificationRecord,
    ImageDamageAssessment,
    ImageQualityAssessment,
    MediaRecord,
    QualityStatus,
    ReliefPriorityScore,
    VerificationStatus,
)
from scoring.relief_priority import LocationScoringResult, score_location_and_persist


class EvidenceCombinationOutcome(BaseModel):
    """Transparent summary of combined Gemini and optional Roboflow outputs."""

    model_config = ConfigDict(extra="forbid")

    has_model_conflict: bool
    human_review_required: bool
    evidence_summary: str


class PipelineRunResult(BaseModel):
    """Structured output returned by `assess_media`."""

    model_config = ConfigDict(extra="forbid")

    media: MediaRecord
    quality: ImageQualityAssessment
    assessment: ImageDamageAssessment
    roboflow_result: RoboflowAssessmentResult | None = None
    severity_score: DamageSeverityScore | None = None
    relief_priority: ReliefPriorityScore | None = None
    severity_assessment_id: str | None = None
    priority_assessment_id: str | None = None
    scoring_skipped_reason: str | None = None


def combine_gemini_and_roboflow(
    *,
    quality: ImageQualityAssessment,
    gemini_payload: GeminiAssessmentPayload,
    roboflow_result: RoboflowAssessmentResult,
) -> EvidenceCombinationOutcome:
    """Evaluate Gemini semantic findings alongside optional Roboflow bounding boxes.

    Policy:
    - Gemini observations and Roboflow detections remain separate; confidences are
      never averaged and are treated as uncalibrated.
    - Roboflow detections without semantic confirmation do not auto-create damage
      observations, and Gemini non-observation never erases valid detections.
    - Disagreements between Gemini and Roboflow, uncertain quality, or uncertain
      model findings always flag `human_review_required = True`.
    """
    notes: list[str] = []
    has_conflict = False
    review_required = False

    if quality.status == QualityStatus.UNCERTAIN:
        review_required = True
        notes.append("Image quality is 'uncertain'; assessment is provisional and requires human review.")

    bldg = gemini_payload.building_damage
    road = gemini_payload.road_damage

    if bldg.observation_status == "uncertain":
        review_required = True
        notes.append("Gemini marked building damage observation as 'uncertain'.")
    if road.observation_status == "uncertain":
        review_required = True
        notes.append("Gemini marked road damage observation as 'uncertain'.")
    if gemini_payload.human_review_recommended:
        review_required = True
        notes.append("Gemini recommended human review.")

    detections: list[BoundingBoxDetection] = roboflow_result.detections
    rf_bldg = [d for d in detections if d.domain == DamageDomain.BUILDING]
    rf_road = [d for d in detections if d.domain == DamageDomain.ROAD]

    if roboflow_result.status == "disabled":
        notes.append(roboflow_result.reason)
    elif roboflow_result.status == "failed":
        notes.append(
            f"Roboflow detection failed ({roboflow_result.error_message}); "
            "Gemini observations retained without Roboflow bounding boxes."
        )
    else:
        notes.append(roboflow_result.reason)
        if rf_bldg and not bldg.observed:
            has_conflict = True
            review_required = True
            notes.append(
                f"Conflict: Roboflow detected {len(rf_bldg)} building box(es) while "
                f"Gemini reported building observation_status='{bldg.observation_status}'."
            )
        if rf_road and not road.observed:
            has_conflict = True
            review_required = True
            notes.append(
                f"Conflict: Roboflow detected {len(rf_road)} road box(es) while "
                f"Gemini reported road observation_status='{road.observation_status}'."
            )
        if bldg.observed and not rf_bldg:
            notes.append(
                "Gemini observed building damage with no matching Roboflow building detections; "
                "Gemini observation preserved (missing detections are not zero damage)."
            )
        if road.observed and not rf_road:
            notes.append(
                "Gemini observed road damage with no matching Roboflow road detections; "
                "Gemini observation preserved (missing detections are not zero damage)."
            )

    if not notes:
        notes.append("Gemini building/road observations validated; no conflicts flagged.")

    return EvidenceCombinationOutcome(
        has_model_conflict=has_conflict,
        human_review_required=review_required,
        evidence_summary=" ".join(notes),
    )


def assess_media(
    media_id: str,
    *,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
    gemini_client: GeminiClient | None = None,
    roboflow_client: RoboflowClient | None = None,
    run_scoring: bool = True,
) -> PipelineRunResult:
    """Run quality-gated Gemini + optional Roboflow assessment and persistence for a MediaRecord."""
    cfg = config or load_config()
    target_db = Path(db_path) if db_path is not None else cfg.db_path

    media = get_media_record(media_id, target_db, config=cfg)
    if media is None:
        raise RecordNotFoundError(f"Media '{media_id}' does not exist.")

    original_path = Path(media.preserved_original_path)

    # 1. Verify original preserved image exists and is readable before any AI call
    if not original_path.exists() or not original_path.is_file():
        missing_quality = ImageQualityAssessment(
            media_id=media.media_id,
            status=QualityStatus.UNUSABLE,
            issues=[],
            blur_score=0.0,
            haze_score=1.0,
            width=0,
            height=0,
            brightness_score=0.0,
            contrast_score=0.0,
            obstruction_score=1.0,
            requires_human_review=True,
            unusable_reason=f"Preserved original file missing or unreadable: {original_path}",
            preserved_original_path=media.preserved_original_path,
            notes=f"Preserved original file missing or unreadable: {original_path}",
        )
        placeholder = create_unusable_assessment_placeholder(media, missing_quality)
        save_image_assessment(placeholder, target_db, origin=media.origin, config=cfg)
        return PipelineRunResult(
            media=media,
            quality=missing_quality,
            assessment=placeholder,
            roboflow_result=None,
            scoring_skipped_reason="Original media file missing/unreadable; AI and scoring skipped.",
        )

    # 2. Retrieve existing quality assessment or evaluate with the quality module
    quality = get_latest_quality_assessment(media.media_id, target_db, config=cfg)
    if quality is None:
        quality = assess_image_quality(
            original_path,
            media_id=media.media_id,
            preserved_original_path=media.preserved_original_path,
            thresholds=cfg.quality_thresholds,
        )
        save_quality_assessment(quality, target_db, config=cfg)

    # 3. Unusable quality gate: never send to AI, never fabricate zero damage
    if quality.status == QualityStatus.UNUSABLE:
        placeholder = create_unusable_assessment_placeholder(media, quality)
        save_image_assessment(placeholder, target_db, origin=media.origin, config=cfg)
        return PipelineRunResult(
            media=media,
            quality=quality,
            assessment=placeholder,
            roboflow_result=None,
            scoring_skipped_reason=(
                "Image classified as 'unusable'; AI assessment skipped and scoring not invoked."
            ),
        )

    # 4. Run Gemini (primary semantic interpreter)
    g_client = gemini_client or GeminiClient(cfg)
    assessment_id = f"assess_{uuid.uuid4().hex[:12]}"

    try:
        gemini_payload = g_client.assess_image(original_path, quality=quality)
    except GeminiClientError as exc:
        failed_assessment = ImageDamageAssessment(
            assessment_id=assessment_id,
            media_id=media.media_id,
            location_code=media.location_code,
            quality=quality,
            building_damage=None,
            road_damage=None,
            detections=[],
            model_name=cfg.gemini_model or None,
            assessment_status="failed",
            human_review_required=True,
            evidence_summary="Gemini assessment failed; no damage findings fabricated.",
            error_message=str(exc),
        )
        save_image_assessment(failed_assessment, target_db, origin=media.origin, config=cfg)
        return PipelineRunResult(
            media=media,
            quality=quality,
            assessment=failed_assessment,
            roboflow_result=None,
            scoring_skipped_reason=(
                f"Gemini assessment failed ({exc}); scoring skipped rather than fabricating damage."
            ),
        )

    # 5. Run optional, capability-verified Roboflow detection
    rf_client = roboflow_client or RoboflowClient(cfg)
    rf_result = rf_client.detect_damage(original_path)

    # 6. Combine Gemini and Roboflow evidence transparently
    combined = combine_gemini_and_roboflow(
        quality=quality,
        gemini_payload=gemini_payload,
        roboflow_result=rf_result,
    )

    assessment = ImageDamageAssessment(
        assessment_id=assessment_id,
        media_id=media.media_id,
        location_code=media.location_code,
        quality=quality,
        building_damage=gemini_payload.building_damage,
        road_damage=gemini_payload.road_damage,
        detections=rf_result.detections,
        model_name=cfg.gemini_model or None,
        assessment_status="completed",
        human_review_required=combined.human_review_required,
        has_model_conflict=combined.has_model_conflict,
        limitations=gemini_payload.overall_limitations,
        evidence_summary=combined.evidence_summary,
        error_message=rf_result.error_message if rf_result.status == "failed" else None,
    )
    save_image_assessment(assessment, target_db, origin=media.origin, config=cfg)

    # 7. Invoke existing scoring engine ONLY when valid analysable evidence is produced
    has_evaluable_domain = (
        assessment.building_damage is not None
        and assessment.building_damage.observation_status != "uncertain"
    ) or (
        assessment.road_damage is not None
        and assessment.road_damage.observation_status != "uncertain"
    )
    if not run_scoring:
        return PipelineRunResult(
            media=media,
            quality=quality,
            assessment=assessment,
            roboflow_result=rf_result,
            scoring_skipped_reason="Scoring disabled by caller (run_scoring=False).",
        )

    if quality.status != QualityStatus.ANALYSABLE or not has_evaluable_domain:
        return PipelineRunResult(
            media=media,
            quality=quality,
            assessment=assessment,
            roboflow_result=rf_result,
            scoring_skipped_reason=(
                "Provisional/uncertain observation requires human review before location scoring."
            ),
        )

    scoring_res: LocationScoringResult = score_location_and_persist(
        media.location_code,
        db_path=target_db,
        config=cfg,
    )
    return PipelineRunResult(
        media=media,
        quality=quality,
        assessment=assessment,
        roboflow_result=rf_result,
        severity_score=scoring_res.severity,
        relief_priority=scoring_res.relief_priority,
        severity_assessment_id=scoring_res.severity_assessment_id,
        priority_assessment_id=scoring_res.priority_assessment_id,
    )


def submit_human_verification(
    *,
    assessment_id: str,
    status: VerificationStatus,
    reviewer_name: str,
    building_severity_override: DamageSeverityLevel | None = None,
    road_severity_override: DamageSeverityLevel | None = None,
    notes: str = "",
    reviewed_at: datetime | None = None,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
    rescore_location: bool = True,
) -> tuple[HumanVerificationRecord, LocationScoringResult | None]:
    """Record an explicit human verification decision and optionally rescore location."""
    from db.database import get_image_assessment

    cfg = config or load_config()
    target_db = Path(db_path) if db_path is not None else cfg.db_path
    assessment = get_image_assessment(assessment_id, target_db, config=cfg)
    if assessment is None:
        raise RecordNotFoundError(f"Assessment '{assessment_id}' does not exist.")

    record = HumanVerificationRecord(
        verification_id=f"ver_{uuid.uuid4().hex[:12]}",
        media_id=assessment.media_id,
        assessment_id=assessment.assessment_id,
        location_code=assessment.location_code,
        status=status,
        reviewer_name=reviewer_name,
        building_severity_override=building_severity_override,
        road_severity_override=road_severity_override,
        notes=notes,
        original_image_path=assessment.quality.preserved_original_path,
        **(
            {"reviewed_at": reviewed_at}
            if reviewed_at is not None
            else {}
        ),
    )
    saved = save_human_verification(record, target_db, config=cfg)

    scoring_res: LocationScoringResult | None = None
    if rescore_location:
        scoring_res = score_location_and_persist(
            assessment.location_code,
            db_path=target_db,
            config=cfg,
        )
    return saved, scoring_res
