"""Controlled original-image ingestion with format, safety, and provenance checks."""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Literal

from PIL import Image, JpegImagePlugin, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict

from config import AppConfig, IngestionConfig, load_config
from db.database import (
    OverwriteProtectionError,
    RecordNotFoundError,
    get_location,
    save_image_assessment,
    save_media_record,
    save_quality_assessment,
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

_FORMAT_TO_EXT: dict[str, str] = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ImageIngestionError(Exception):
    """Base error for failed image ingestion."""


class UnsafePathError(ImageIngestionError):
    """Raised when a filename or location code contains path-traversal or unsafe characters."""


class UnsupportedMediaError(ImageIngestionError):
    """Raised when decoded media format is not in the configured allow-list."""


class CorruptedMediaError(ImageIngestionError):
    """Raised when an image file is empty, unreadable, or fails decoding."""


class FileSizeLimitError(ImageIngestionError):
    """Raised when a file exceeds configured maximum byte size."""


class ImageDimensionsError(ImageIngestionError):
    """Raised when an image exceeds configured pixel/dimension limits."""


class IngestedImageResult(BaseModel):
    """Result returned by `ingest_image` containing metadata, quality, and optional placeholder."""

    model_config = ConfigDict(extra="forbid")

    media: MediaRecord
    quality: ImageQualityAssessment
    unusable_placeholder: ImageDamageAssessment | None = None
    sha256: str
    file_size_bytes: int
    detected_format: str


def validate_safe_filename(filename: str) -> str:
    """Validate that `filename` is a plain single-segment name without traversal."""
    if not filename or not filename.strip():
        raise UnsafePathError("Filename must not be empty.")
    if "\x00" in filename:
        raise UnsafePathError("Filename contains null byte.")
    if "/" in filename or "\\" in filename:
        raise UnsafePathError(f"Filename must not contain directory separators: {filename!r}")
    if ":" in filename:
        raise UnsafePathError(f"Filename must not contain drive or stream separator: {filename!r}")
    stripped = filename.strip()
    if stripped in {".", ".."} or ".." in Path(stripped).parts:
        raise UnsafePathError(f"Unsafe path traversal component in filename: {filename!r}")
    return stripped


def sanitize_stem(filename: str, fallback: str = "upload") -> str:
    """Produce a safe filesystem stem from a validated original filename."""
    stem = Path(filename).stem
    cleaned = _SAFE_NAME_RE.sub("_", stem).strip("._-")
    return (cleaned or fallback)[:64]


def validate_safe_location_segment(location_code: str) -> str:
    """Validate and normalize a location code for use as a storage subdirectory."""
    if not location_code or not location_code.strip():
        raise UnsafePathError("location_code must not be empty.")
    if "\x00" in location_code or "/" in location_code or "\\" in location_code or ".." in location_code:
        raise UnsafePathError(f"Unsafe location_code for storage path: {location_code!r}")
    cleaned = _SAFE_NAME_RE.sub("_", location_code.strip()).strip("._-")
    if not cleaned:
        raise UnsafePathError(f"location_code yielded empty storage segment: {location_code!r}")
    return cleaned


def _decode_and_validate_image_bytes(
    raw_bytes: bytes,
    ingestion_cfg: IngestionConfig,
) -> tuple[str, int, int]:
    """Decode bytes with Pillow and verify format and dimensions without trusting extensions."""
    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            detected_format = (probe.format or "").upper()
            # DJI UAV cameras and modern cameras often embed an MPF preview inside a JPEG stream (Pillow format 'MPO').
            if detected_format == "MPO" and isinstance(probe, JpegImagePlugin.JpegImageFile):
                detected_format = "JPEG"
            probe.verify()
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            width, height = img.size
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise CorruptedMediaError(f"File is not a valid readable image: {exc}") from exc

    allowed = {fmt.upper() for fmt in ingestion_cfg.supported_image_formats}
    if detected_format not in allowed:
        raise UnsupportedMediaError(
            f"Unsupported image format '{detected_format or 'unknown'}'. "
            f"Supported formats: {sorted(allowed)}"
        )

    if width <= 0 or height <= 0:
        raise ImageDimensionsError(f"Invalid image dimensions: {width}x{height}.")
    if (
        width > ingestion_cfg.max_image_width_px
        or height > ingestion_cfg.max_image_height_px
        or (width * height) > ingestion_cfg.max_image_pixels
    ):
        raise ImageDimensionsError(
            f"Image dimensions {width}x{height} exceed configured limits "
            f"({ingestion_cfg.max_image_width_px}x{ingestion_cfg.max_image_height_px}, "
            f"{ingestion_cfg.max_image_pixels} pixels)."
        )

    return detected_format, width, height


def ingest_image(
    *,
    location_code: str,
    source_path: Path | str | None = None,
    raw_bytes: bytes | None = None,
    original_filename: str | None = None,
    capture_phase: Literal["before", "after"] = "after",
    capture_timestamp: datetime | None = None,
    config: AppConfig | None = None,
    db_path: Path | str | None = None,
    persist: bool = True,
) -> IngestedImageResult:
    """Validate, preserve unmodified on disk, quality-check, and optionally persist an image.

    Provide either `source_path` or (`raw_bytes` + `original_filename`). The preserved
    original file is written with a unique collision-free name using exclusive file
    creation so existing files are never overwritten.
    """
    cfg = config or load_config()
    if (source_path is None and raw_bytes is None) or (
        source_path is not None and raw_bytes is not None
    ):
        raise ValueError("Provide exactly one of 'source_path' or 'raw_bytes'.")

    safe_loc_segment = validate_safe_location_segment(location_code)

    if source_path is not None:
        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"Source image file does not exist: {src}")
        if not src.is_file():
            raise ImageIngestionError(f"Source path is not a regular file: {src}")
        resolved_filename = validate_safe_filename(original_filename or src.name)
        file_size = src.stat().st_size
        if file_size == 0:
            raise CorruptedMediaError("Image file is empty (0 bytes).")
        if file_size > cfg.ingestion.max_image_file_size_bytes:
            raise FileSizeLimitError(
                f"Image file size {file_size} bytes exceeds limit "
                f"{cfg.ingestion.max_image_file_size_bytes} bytes."
            )
        payload = src.read_bytes()
    else:
        assert raw_bytes is not None
        if original_filename is None:
            raise ValueError("'original_filename' is required when passing 'raw_bytes'.")
        resolved_filename = validate_safe_filename(original_filename)
        payload = raw_bytes
        file_size = len(payload)
        if file_size == 0:
            raise CorruptedMediaError("Image payload is empty (0 bytes).")
        if file_size > cfg.ingestion.max_image_file_size_bytes:
            raise FileSizeLimitError(
                f"Image payload size {file_size} bytes exceeds limit "
                f"{cfg.ingestion.max_image_file_size_bytes} bytes."
            )

    detected_format, _, _ = _decode_and_validate_image_bytes(payload, cfg.ingestion)
    canonical_ext = _FORMAT_TO_EXT.get(detected_format, f".{detected_format.lower()}")

    target_db = Path(db_path) if db_path is not None else cfg.db_path
    if persist:
        loc_record = get_location(location_code, target_db, config=cfg)
        if loc_record is None:
            raise RecordNotFoundError(
                f"Cannot ingest image: location '{location_code}' does not exist."
            )
        if loc_record.origin == DataOrigin.SIMULATED:
            raise OverwriteProtectionError(
                f"Cannot attach uploaded media to simulated location '{location_code}'."
            )

    uploads_root = cfg.uploads_dir.resolve()
    location_dir = (uploads_root / safe_loc_segment).resolve()
    if not location_dir.is_relative_to(uploads_root):
        raise UnsafePathError("Resolved upload directory escaped configured uploads_dir.")
    location_dir.mkdir(parents=True, exist_ok=True)

    media_id = f"media_{uuid.uuid4().hex[:12]}"
    safe_stem = sanitize_stem(resolved_filename, fallback="image")
    unique_name = f"{safe_stem}_{uuid.uuid4().hex[:10]}{canonical_ext}"
    dest_path = (location_dir / unique_name).resolve()
    if not dest_path.is_relative_to(uploads_root):
        raise UnsafePathError("Resolved image destination escaped configured uploads_dir.")

    # Exclusive creation guarantees no existing file is ever overwritten.
    with dest_path.open("xb") as handle:
        handle.write(payload)

    sha256_hex = hashlib.sha256(payload).hexdigest()
    preserved_str = str(dest_path)

    quality = assess_image_quality(
        dest_path,
        media_id=media_id,
        preserved_original_path=preserved_str,
        thresholds=cfg.quality_thresholds,
    )

    media = MediaRecord(
        media_id=media_id,
        location_code=location_code,
        original_filename=resolved_filename,
        preserved_original_path=preserved_str,
        media_type="image",
        source_video_path=None,
        frame_timestamp_seconds=None,
        capture_timestamp=capture_timestamp,
        capture_phase=capture_phase,
        origin=DataOrigin.UPLOADED,
    )

    unusable_placeholder: ImageDamageAssessment | None = None
    if quality.status == QualityStatus.UNUSABLE:
        unusable_placeholder = create_unusable_assessment_placeholder(media, quality)

    if persist:
        save_media_record(media, target_db, config=cfg)
        if unusable_placeholder is not None:
            save_image_assessment(
                unusable_placeholder,
                target_db,
                origin=DataOrigin.UPLOADED,
                config=cfg,
            )
        else:
            save_quality_assessment(quality, target_db, config=cfg)

    return IngestedImageResult(
        media=media,
        quality=quality,
        unusable_placeholder=unusable_placeholder,
        sha256=sha256_hex,
        file_size_bytes=file_size,
        detected_format=detected_format,
    )
