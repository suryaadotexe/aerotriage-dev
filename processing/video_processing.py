"""Controlled OpenCV video validation and deterministic frame extraction."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal

import cv2
from pydantic import BaseModel, ConfigDict

from config import AppConfig, VideoProcessingConfig, load_config
from db.database import (
    OverwriteProtectionError,
    RecordNotFoundError,
    get_location,
    save_image_assessment,
    save_media_record,
    save_quality_assessment,
)
from processing.image_ingestion import (
    UnsafePathError,
    sanitize_stem,
    validate_safe_filename,
    validate_safe_location_segment,
)
from processing.image_quality import (
    assess_image_quality,
    create_unusable_assessment_placeholder,
)
from schemas import (
    DataOrigin,
    ImageDamageAssessment,
    ImageQualityAssessment,
    MediaRecord,
    QualityStatus,
)


class VideoProcessingError(Exception):
    """Raised when a video cannot be validated, opened, or decoded safely."""


class VideoMetadata(BaseModel):
    """Extracted metadata for a validated video file."""

    model_config = ConfigDict(extra="forbid")

    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    file_size_bytes: int
    preserved_video_path: str


class ExtractedFrameResult(BaseModel):
    """Single extracted video frame with source video linkage and optional quality check."""

    model_config = ConfigDict(extra="forbid")

    media: MediaRecord
    frame_index: int
    frame_timestamp_seconds: float
    quality: ImageQualityAssessment | None = None
    unusable_placeholder: ImageDamageAssessment | None = None


class VideoExtractionResult(BaseModel):
    """Complete output of `process_video_for_frames`."""

    model_config = ConfigDict(extra="forbid")

    video_media: MediaRecord
    metadata: VideoMetadata
    extracted_frames: list[ExtractedFrameResult]
    sampling_note: str


def _validate_video_input(
    video_path: Path | str,
    video_cfg: VideoProcessingConfig,
    original_filename: str | None = None,
) -> tuple[Path, str, int]:
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file does not exist: {src}")
    if not src.is_file():
        raise VideoProcessingError(f"Video path is not a regular file: {src}")

    resolved_name = validate_safe_filename(original_filename or src.name)
    ext = Path(resolved_name).suffix.lower()
    allowed_exts = {e.lower() for e in video_cfg.supported_video_extensions}
    if ext not in allowed_exts:
        raise VideoProcessingError(
            f"Unsupported video extension '{ext or 'none'}'. "
            f"Supported extensions: {sorted(allowed_exts)}"
        )

    file_size = src.stat().st_size
    if file_size == 0:
        raise VideoProcessingError("Video file is empty (0 bytes).")
    if file_size > video_cfg.max_video_file_size_bytes:
        raise VideoProcessingError(
            f"Video size {file_size} bytes exceeds configured limit "
            f"{video_cfg.max_video_file_size_bytes} bytes."
        )
    return src, resolved_name, file_size


def extract_video_metadata(
    video_path: Path | str,
    *,
    video_config: VideoProcessingConfig | None = None,
) -> VideoMetadata:
    """Open a video with OpenCV, extract metadata, and always release capture resources."""
    vcfg = video_config or VideoProcessingConfig()
    src, _, file_size = _validate_video_input(video_path, vcfg)

    cap = cv2.VideoCapture(str(src))
    try:
        if not cap.isOpened():
            raise VideoProcessingError(f"OpenCV could not open video file: {src}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ret, first_frame = cap.read()
        if not ret or first_frame is None or first_frame.size == 0:
            raise VideoProcessingError(
                f"Video contains zero decodable frames or is corrupted: {src}"
            )

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]
        if width <= 0 or height <= 0:
            raise VideoProcessingError(f"Invalid video frame dimensions: {width}x{height}")

        if frame_count <= 0:
            # Some containers omit CAP_PROP_FRAME_COUNT; count remaining readable frames safely.
            counted = 1
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                counted += 1
            frame_count = counted

        duration_seconds = (frame_count / fps) if fps > 0.0 else 0.0
    finally:
        cap.release()

    return VideoMetadata(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_seconds=round(duration_seconds, 3),
        file_size_bytes=file_size,
        preserved_video_path=str(src.resolve()),
    )


def process_video_for_frames(
    *,
    location_code: str,
    source_path: Path | str,
    original_filename: str | None = None,
    capture_phase: Literal["before", "after"] = "after",
    capture_timestamp: datetime | None = None,
    assess_quality: bool = True,
    config: AppConfig | None = None,
    db_path: Path | str | None = None,
    persist: bool = True,
) -> VideoExtractionResult:
    """Preserve original video, extract sampled frames deterministically, and optionally persist."""
    cfg = config or load_config()
    safe_loc_segment = validate_safe_location_segment(location_code)
    src, resolved_filename, file_size = _validate_video_input(
        source_path, cfg.video, original_filename=original_filename
    )

    target_db = Path(db_path) if db_path is not None else cfg.db_path
    if persist:
        loc_record = get_location(location_code, target_db, config=cfg)
        if loc_record is None:
            raise RecordNotFoundError(
                f"Cannot process video: location '{location_code}' does not exist."
            )
        if loc_record.origin == DataOrigin.SIMULATED:
            raise OverwriteProtectionError(
                f"Cannot attach uploaded video to simulated location '{location_code}'."
            )

    # Validate video readability and duration BEFORE writing preserved copy
    pre_metadata = extract_video_metadata(src, video_config=cfg.video)
    if pre_metadata.duration_seconds > cfg.video.max_video_duration_seconds:
        raise VideoProcessingError(
            f"Video duration {pre_metadata.duration_seconds:.2f}s exceeds limit "
            f"{cfg.video.max_video_duration_seconds:.2f}s."
        )

    uploads_root = cfg.uploads_dir.resolve()
    video_dir = (uploads_root / safe_loc_segment).resolve()
    frames_root = cfg.frames_dir.resolve()
    frame_loc_dir = (frames_root / safe_loc_segment).resolve()
    if not video_dir.is_relative_to(uploads_root):
        raise UnsafePathError("Resolved video storage directory escaped uploads_dir.")

    video_dir.mkdir(parents=True, exist_ok=True)
    frame_loc_dir.mkdir(parents=True, exist_ok=True)

    video_stem = sanitize_stem(resolved_filename, fallback="video")
    ext = Path(resolved_filename).suffix.lower()
    preserved_video_path = (
        video_dir / f"{video_stem}_{uuid.uuid4().hex[:10]}{ext}"
    ).resolve()
    if not preserved_video_path.is_relative_to(uploads_root):
        raise UnsafePathError("Resolved video path escaped uploads_dir.")

    # Copy original video bytes without modifying or deleting the source file.
    video_bytes = src.read_bytes()
    with preserved_video_path.open("xb") as handle:
        handle.write(video_bytes)

    metadata = pre_metadata.model_copy(
        update={"preserved_video_path": str(preserved_video_path)}
    )

    fps = metadata.fps
    frame_step = (
        max(1, int(round(fps * cfg.video.sampling_interval_seconds)))
        if fps > 0.0
        else 1
    )
    target_indices = list(range(0, metadata.frame_count, frame_step))[
        : cfg.video.max_extracted_frames
    ]

    video_media_id = f"vid_{uuid.uuid4().hex[:12]}"
    video_media = MediaRecord(
        media_id=video_media_id,
        location_code=location_code,
        original_filename=resolved_filename,
        preserved_original_path=str(preserved_video_path),
        media_type="video",
        source_video_path=str(preserved_video_path),
        frame_timestamp_seconds=None,
        capture_timestamp=capture_timestamp,
        capture_phase=capture_phase,
        origin=DataOrigin.UPLOADED,
    )

    frame_ext = ".png" if cfg.video.frame_image_format == "PNG" else ".jpg"
    extracted: list[ExtractedFrameResult] = []

    cap = cv2.VideoCapture(str(preserved_video_path))
    try:
        if not cap.isOpened():
            raise VideoProcessingError(
                f"OpenCV could not reopen preserved video: {preserved_video_path}"
            )
        for frame_idx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None or frame_bgr.size == 0:
                continue

            frame_ts = round(frame_idx / fps, 3) if fps > 0.0 else 0.0
            frame_media_id = f"frame_{uuid.uuid4().hex[:12]}"
            frame_filename = (
                f"{video_stem}_f{frame_idx:06d}_{uuid.uuid4().hex[:8]}{frame_ext}"
            )
            frame_path = (frame_loc_dir / frame_filename).resolve()
            if not frame_path.is_relative_to(frames_root):
                raise UnsafePathError("Resolved frame path escaped frames_dir.")

            wrote = cv2.imwrite(str(frame_path), frame_bgr)
            if not wrote or not frame_path.exists():
                raise VideoProcessingError(
                    f"Failed to write extracted frame {frame_idx} to {frame_path}"
                )

            frame_media = MediaRecord(
                media_id=frame_media_id,
                location_code=location_code,
                original_filename=frame_filename,
                preserved_original_path=str(frame_path),
                media_type="video_frame",
                source_video_path=str(preserved_video_path),
                frame_timestamp_seconds=frame_ts,
                capture_timestamp=capture_timestamp,
                capture_phase=capture_phase,
                origin=DataOrigin.UPLOADED,
            )

            quality: ImageQualityAssessment | None = None
            placeholder: ImageDamageAssessment | None = None
            if assess_quality:
                quality = assess_image_quality(
                    frame_path,
                    media_id=frame_media_id,
                    preserved_original_path=str(frame_path),
                    thresholds=cfg.quality_thresholds,
                )
                if quality.status == QualityStatus.UNUSABLE:
                    placeholder = create_unusable_assessment_placeholder(
                        frame_media, quality
                    )

            extracted.append(
                ExtractedFrameResult(
                    media=frame_media,
                    frame_index=frame_idx,
                    frame_timestamp_seconds=frame_ts,
                    quality=quality,
                    unusable_placeholder=placeholder,
                )
            )
    finally:
        cap.release()

    if not extracted:
        raise VideoProcessingError(
            "Video opened successfully but zero frames could be extracted."
        )

    if persist:
        save_media_record(video_media, target_db, config=cfg)
        for item in extracted:
            save_media_record(item.media, target_db, config=cfg)
            if item.unusable_placeholder is not None:
                save_image_assessment(
                    item.unusable_placeholder,
                    target_db,
                    origin=DataOrigin.UPLOADED,
                    config=cfg,
                )
            elif item.quality is not None:
                save_quality_assessment(item.quality, target_db, config=cfg)

    sampling_note = (
        f"Sampled {len(extracted)} representative frame(s) at "
        f"{cfg.video.sampling_interval_seconds}s intervals (max={cfg.video.max_extracted_frames}); "
        "extracted frames do not represent every moment of the video."
    )

    return VideoExtractionResult(
        video_media=video_media,
        metadata=metadata,
        extracted_frames=extracted,
        sampling_note=sampling_note,
    )
