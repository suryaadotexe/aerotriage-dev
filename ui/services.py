"""Read-only UI query helpers, flagged-item filtering, and workflow orchestration."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from ai.assessment_pipeline import PipelineRunResult, assess_media
from ai.gemini_client import GeminiClient
from ai.roboflow_client import RoboflowClient
from config import AppConfig, load_config
from db.database import (
    get_location_report,
    list_assessments_for_location,
    list_human_verifications,
    list_locations,
    list_media_for_location,
)
from processing.image_ingestion import IngestedImageResult, ingest_image
from processing.video_processing import VideoExtractionResult, process_video_for_frames
from schemas import (
    BoundingBoxDetection,
    DamageDomain,
    DataOrigin,
    HumanVerificationRecord,
    ImageDamageAssessment,
    LocationAssessmentReport,
    LocationRecord,
    MediaRecord,
    QualityStatus,
    ReliefPriorityTier,
    VerificationStatus,
)


@dataclass(frozen=True)
class LocationSummaryRow:
    """Single row combining latest assessment report, media counts, and review state."""

    location: LocationRecord
    report: LocationAssessmentReport
    media_records: list[MediaRecord]
    verifications: list[HumanVerificationRecord]
    total_media_count: int
    image_count: int
    video_count: int
    video_frame_count: int
    failed_assessment_count: int
    conflict_count: int
    pending_review_count: int
    verified_count: int
    rejected_count: int
    human_review_status: str


@dataclass
class ProvenanceMetrics:
    """Aggregated counts strictly scoped to a single DataOrigin (uploaded or simulated)."""

    origin: DataOrigin
    total_locations: int = 0
    total_media: int = 0
    analysable_images: int = 0
    uncertain_images: int = 0
    unusable_images: int = 0
    failed_assessments: int = 0
    locations_requiring_review: int = 0
    major_building_locations: int = 0
    major_road_locations: int = 0
    high_or_critical_priority_locations: int = 0


@dataclass(frozen=True)
class FlaggedAssessmentItem:
    """Assessment item surfaced in the Human Verification Centre."""

    location: LocationRecord
    media: MediaRecord | None
    assessment: ImageDamageAssessment
    latest_verification: HumanVerificationRecord | None
    flag_reasons: list[str]
    current_review_status: str


@dataclass
class BatchProcessingItemStatus:
    """UI status record for one uploaded file or extracted video frame."""

    filename: str
    media_kind: str
    status_label: str
    detail: str
    media_id: str | None = None
    assessment_id: str | None = None
    requires_review: bool = False
    is_error: bool = False


def derive_location_review_summary(
    assessments: list[ImageDamageAssessment],
    verifications: list[HumanVerificationRecord],
) -> tuple[str, int, int, int]:
    """Return (status_label, pending_count, verified_count, rejected_count)."""
    if not assessments:
        return "No assessments", 0, 0, 0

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
        label = "Pending review"
    elif pending > 0 and verified > 0:
        label = "Partially reviewed"
    elif rejected == len(assessments):
        label = "Rejected unusable"
    elif verified > 0:
        label = "Verified"
    else:
        label = "No review flagged"

    return label, pending, verified, rejected


def load_location_summaries(
    *,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
    include_simulated: bool = True,
) -> list[LocationSummaryRow]:
    """Read-only query assembling latest report, media, and review summaries."""
    cfg = config or load_config()
    target_db = Path(db_path) if db_path is not None else cfg.db_path
    locations = list_locations(target_db, config=cfg)
    if not include_simulated:
        locations = [loc for loc in locations if loc.origin != DataOrigin.SIMULATED]

    rows: list[LocationSummaryRow] = []
    for loc in locations:
        report = get_location_report(loc.location_code, target_db, config=cfg)
        if report is None:
            continue
        media = list_media_for_location(loc.location_code, target_db, config=cfg)
        vers = list_human_verifications(
            target_db, location_code=loc.location_code, config=cfg
        )
        review_label, pending, verified, rejected = derive_location_review_summary(
            report.image_assessments, vers
        )
        rows.append(
            LocationSummaryRow(
                location=loc,
                report=report,
                media_records=media,
                verifications=vers,
                total_media_count=len(media) or len(report.image_assessments),
                image_count=sum(1 for m in media if m.media_type == "image"),
                video_count=sum(1 for m in media if m.media_type == "video"),
                video_frame_count=sum(1 for m in media if m.media_type == "video_frame"),
                failed_assessment_count=sum(
                    1 for a in report.image_assessments if a.assessment_status == "failed"
                ),
                conflict_count=sum(
                    1 for a in report.image_assessments if a.has_model_conflict
                ),
                pending_review_count=pending,
                verified_count=verified,
                rejected_count=rejected,
                human_review_status=review_label,
            )
        )
    return rows


def compute_provenance_metrics(
    summaries: list[LocationSummaryRow], origin: DataOrigin
) -> ProvenanceMetrics:
    """Compute dashboard metrics strictly for one provenance (uploaded OR simulated)."""
    scoped = [row for row in summaries if row.location.origin == origin]
    metrics = ProvenanceMetrics(origin=origin, total_locations=len(scoped))

    for row in scoped:
        metrics.total_media += row.total_media_count
        metrics.failed_assessments += row.failed_assessment_count
        if row.pending_review_count > 0:
            metrics.locations_requiring_review += 1

        # Count latest quality tier per unique media_id in assessments
        latest_by_media: dict[str, ImageDamageAssessment] = {}
        for ass in sorted(
            row.report.image_assessments,
            key=lambda a: (a.created_at, a.assessment_id),
        ):
            latest_by_media[ass.media_id] = ass

        for ass in latest_by_media.values():
            if ass.quality.status == QualityStatus.ANALYSABLE:
                metrics.analysable_images += 1
            elif ass.quality.status == QualityStatus.UNCERTAIN:
                metrics.uncertain_images += 1
            else:
                metrics.unusable_images += 1

        sev = row.report.severity
        if sev.building_severity_score is not None and sev.building_severity_score >= 75.0:
            metrics.major_building_locations += 1
        if sev.road_severity_score is not None and sev.road_severity_score >= 75.0:
            metrics.major_road_locations += 1

        tier = row.report.relief_priority.priority_tier
        if tier in {ReliefPriorityTier.HIGH, ReliefPriorityTier.CRITICAL}:
            metrics.high_or_critical_priority_locations += 1

    return metrics


def collect_flagged_items(
    *,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
    include_simulated: bool = True,
) -> list[FlaggedAssessmentItem]:
    """Gather all assessments requiring human attention or already in the verification queue."""
    summaries = load_location_summaries(
        db_path=db_path, config=config, include_simulated=include_simulated
    )
    flagged: list[FlaggedAssessmentItem] = []

    for row in summaries:
        media_map = {m.media_id: m for m in row.media_records}
        latest_ver_map: dict[str, HumanVerificationRecord] = {}
        for rec in sorted(
            row.verifications, key=lambda v: (v.reviewed_at, v.verification_id)
        ):
            latest_ver_map[rec.assessment_id] = rec

        for ass in row.report.image_assessments:
            reasons: list[str] = []
            if ass.quality.status == QualityStatus.UNCERTAIN:
                reasons.append("Uncertain image quality")
            elif ass.quality.status == QualityStatus.UNUSABLE:
                reasons.append("Unusable image quality")
            if ass.assessment_status == "failed":
                reasons.append("AI assessment failed")
            if ass.has_model_conflict:
                reasons.append("Gemini/Roboflow model conflict")
            if (
                ass.building_damage is not None
                and ass.building_damage.observation_status == "uncertain"
            ):
                reasons.append("Uncertain building observation")
            if (
                ass.road_damage is not None
                and ass.road_damage.observation_status == "uncertain"
            ):
                reasons.append("Uncertain road observation")
            for trigger_reason in ass.human_review_reasons:
                if trigger_reason not in reasons:
                    reasons.append(trigger_reason)

            ver = latest_ver_map.get(ass.assessment_id)
            if ass.human_review_required and ver is None:
                reasons.append("Pending human verification")
            elif ver is not None and ver.status == VerificationStatus.PENDING_REVIEW:
                reasons.append("Pending human verification")

            if reasons or ver is not None:
                status_str = (
                    ver.status.value
                    if ver is not None
                    else VerificationStatus.PENDING_REVIEW.value
                )
                flagged.append(
                    FlaggedAssessmentItem(
                        location=row.location,
                        media=media_map.get(ass.media_id),
                        assessment=ass,
                        latest_verification=ver,
                        flag_reasons=reasons or ["Reviewed record"],
                        current_review_status=status_str,
                    )
                )

    return flagged


def find_before_after_pairs(
    media_records: list[MediaRecord],
    *,
    require_existing_files: bool = True,
) -> list[tuple[MediaRecord, MediaRecord]]:
    """Return genuine same-location (before, after) media pairs if available."""
    befores = [m for m in media_records if m.capture_phase == "before"]
    afters = [m for m in media_records if m.capture_phase == "after"]

    if require_existing_files:
        befores = [m for m in befores if Path(m.preserved_original_path).is_file()]
        afters = [m for m in afters if Path(m.preserved_original_path).is_file()]

    pairs: list[tuple[MediaRecord, MediaRecord]] = []
    for idx in range(min(len(befores), len(afters))):
        pairs.append((befores[idx], afters[idx]))
    return pairs


def render_detections_overlay(
    image_path: Path | str,
    detections: list[BoundingBoxDetection],
) -> Image.Image | None:
    """Draw real Roboflow detections onto an in-memory image copy; returns None if missing/empty."""
    path = Path(image_path)
    if not detections or not path.is_file():
        return None
    with Image.open(path) as img:
        canvas = ImageOps.exif_transpose(img).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for det in detections:
        color = "#EF4444" if det.domain == DamageDomain.BUILDING else "#F59E0B"
        draw.rectangle(
            [det.x_min, det.y_min, det.x_max, det.y_max],
            outline=color,
            width=3,
        )
        caption = f"{det.label} ({det.confidence:.2f})"
        text_y = max(0.0, det.y_min - 14.0)
        draw.text((det.x_min + 2.0, text_y), caption, fill=color)
    return canvas


def compute_upload_batch_signature(
    location_code: str, files: list[tuple[str, bytes]]
) -> str:
    """Produce a deterministic signature to prevent duplicate processing on reruns."""
    hasher = hashlib.sha256()
    hasher.update(location_code.encode("utf-8"))
    for name, payload in files:
        hasher.update(name.encode("utf-8"))
        hasher.update(len(payload).to_bytes(8, "big"))
        hasher.update(hashlib.sha256(payload).digest())
    return hasher.hexdigest()


def process_uploaded_files_for_location(
    *,
    location_code: str,
    uploaded_files: list[tuple[str, bytes]],
    capture_phase: str = "after",
    config: AppConfig | None = None,
    db_path: Path | str | None = None,
    gemini_client: GeminiClient | None = None,
    roboflow_client: RoboflowClient | None = None,
    temp_dir: Path | None = None,
) -> list[BatchProcessingItemStatus]:
    """Ingest uploaded images/videos and run quality-gated `assess_media()`."""
    import tempfile

    cfg = config or load_config()
    target_db = Path(db_path) if db_path is not None else cfg.db_path
    video_exts = {ext.lower() for ext in cfg.video.supported_video_extensions}
    statuses: list[BatchProcessingItemStatus] = []

    for orig_name, raw_bytes in uploaded_files:
        ext = Path(orig_name).suffix.lower()
        if ext in video_exts:
            # Write temporary staging copy so process_video_for_frames can validate & preserve
            with tempfile.TemporaryDirectory(
                dir=str(temp_dir) if temp_dir else None
            ) as tmp:
                safe_name = Path(orig_name).name or "upload_video" + ext
                staged_video = Path(tmp) / safe_name
                staged_video.write_bytes(raw_bytes)
                try:
                    vid_res: VideoExtractionResult = process_video_for_frames(
                        location_code=location_code,
                        source_path=staged_video,
                        original_filename=orig_name,
                        capture_phase=capture_phase,  # type: ignore[arg-type]
                        config=cfg,
                        db_path=target_db,
                        persist=True,
                    )
                except Exception as exc:
                    statuses.append(
                        BatchProcessingItemStatus(
                            filename=orig_name,
                            media_kind="video",
                            status_label="Ingestion / Video failed",
                            detail=str(exc),
                            is_error=True,
                        )
                    )
                    continue

            statuses.append(
                BatchProcessingItemStatus(
                    filename=orig_name,
                    media_kind="video",
                    status_label="Frames extracted",
                    detail=vid_res.sampling_note,
                    media_id=vid_res.video_media.media_id,
                )
            )
            for frame_item in vid_res.extracted_frames:
                run_res = assess_media(
                    frame_item.media.media_id,
                    db_path=target_db,
                    config=cfg,
                    gemini_client=gemini_client,
                    roboflow_client=roboflow_client,
                    run_scoring=True,
                )
                statuses.append(_status_from_pipeline(frame_item.media.original_filename, "video_frame", run_res))
            continue

        # Image path
        try:
            ingested: IngestedImageResult = ingest_image(
                location_code=location_code,
                raw_bytes=raw_bytes,
                original_filename=orig_name,
                capture_phase=capture_phase,  # type: ignore[arg-type]
                config=cfg,
                db_path=target_db,
                persist=True,
            )
        except Exception as exc:
            statuses.append(
                BatchProcessingItemStatus(
                    filename=orig_name,
                    media_kind="image",
                    status_label="Ingestion failed",
                    detail=str(exc),
                    is_error=True,
                )
            )
            continue

        run_res = assess_media(
            ingested.media.media_id,
            db_path=target_db,
            config=cfg,
            gemini_client=gemini_client,
            roboflow_client=roboflow_client,
            run_scoring=True,
        )
        statuses.append(_status_from_pipeline(orig_name, "image", run_res))

    return statuses


def _status_from_pipeline(
    filename: str, media_kind: str, run_res: PipelineRunResult
) -> BatchProcessingItemStatus:
    ass = run_res.assessment
    if ass.quality.status == QualityStatus.UNUSABLE:
        return BatchProcessingItemStatus(
            filename=filename,
            media_kind=media_kind,
            status_label="Unusable — assessment skipped",
            detail=ass.assessment_skipped_reason or "Image classified as unusable.",
            media_id=run_res.media.media_id,
            assessment_id=ass.assessment_id,
            requires_review=True,
        )
    if ass.assessment_status == "failed":
        return BatchProcessingItemStatus(
            filename=filename,
            media_kind=media_kind,
            status_label="Assessment failed",
            detail=ass.error_message or "AI assessment failed.",
            media_id=run_res.media.media_id,
            assessment_id=ass.assessment_id,
            requires_review=True,
            is_error=True,
        )
    if ass.has_model_conflict:
        return BatchProcessingItemStatus(
            filename=filename,
            media_kind=media_kind,
            status_label="Model conflict — review required",
            detail=ass.evidence_summary,
            media_id=run_res.media.media_id,
            assessment_id=ass.assessment_id,
            requires_review=True,
        )
    if ass.quality.status == QualityStatus.UNCERTAIN or ass.human_review_required:
        return BatchProcessingItemStatus(
            filename=filename,
            media_kind=media_kind,
            status_label="Uncertain — review required",
            detail=ass.evidence_summary or ass.quality.notes,
            media_id=run_res.media.media_id,
            assessment_id=ass.assessment_id,
            requires_review=True,
        )
    return BatchProcessingItemStatus(
        filename=filename,
        media_kind=media_kind,
        status_label="Assessment completed",
        detail=ass.evidence_summary or "Analysable image assessed and scored.",
        media_id=run_res.media.media_id,
        assessment_id=ass.assessment_id,
        requires_review=False,
    )
