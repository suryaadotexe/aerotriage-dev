"""Pillow/OpenCV image quality safeguards for AeroTriage Odisha.

Classifies aerial imagery into `analysable`, `uncertain`, or `unusable` based on
configurable provisional thresholds. Never infers damage severity and never
treats an unusable image as evidence of no damage.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import QualityThresholdsConfig
from schemas import (
    ImageDamageAssessment,
    ImageQualityAssessment,
    MediaRecord,
    QualityIssue,
    QualityStatus,
)


def _compute_haze_score(rgb_array: np.ndarray, gray_array: np.ndarray, brightness: float) -> float:
    """Estimate a bounded [0.0, 1.0] haze/low-contrast indicator.

    Combines dark-channel atmospheric veil proxy with compressed tonal dynamic
    range. Purely dark underexposed images are gated out so they map to poor
    lighting rather than false haze.
    """
    p5, p95 = np.percentile(gray_array, [5.0, 95.0])
    dynamic_range = float(max(0.0, p95 - p5))
    range_norm = min(1.0, dynamic_range / 180.0)

    dark_channel = np.min(rgb_array, axis=2)
    dark_floor = float(np.mean(dark_channel) / 255.0)
    brightness_gate = min(1.0, brightness / 80.0)

    raw_haze = 0.55 * dark_floor * brightness_gate + 0.45 * (1.0 - range_norm) * brightness_gate
    return float(np.clip(raw_haze, 0.0, 1.0))


def _compute_obstruction_score(gray_array: np.ndarray) -> float:
    """Estimate fraction of 4x4 image tiles that appear featureless or occluded.

    Heuristic only: detects flat regions (e.g., lens cover, solid saturation, or
    heavy uniform cloud) where both tile variance and edge Laplacian energy are
    negligible. Cannot detect all real-world aerial obstructions.
    """
    height, width = gray_array.shape
    rows = min(4, height)
    cols = min(4, width)
    if rows == 0 or cols == 0:
        return 1.0

    row_edges = np.linspace(0, height, rows + 1, dtype=int)
    col_edges = np.linspace(0, width, cols + 1, dtype=int)

    obstructed = 0
    total = rows * cols
    for r in range(rows):
        for c in range(cols):
            tile = gray_array[row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]]
            if tile.size == 0:
                obstructed += 1
                continue
            tile_std = float(np.std(tile))
            tile_lap_var = float(cv2.Laplacian(tile, cv2.CV_64F).var())
            if tile_std < 5.0 and tile_lap_var < 10.0:
                obstructed += 1
    return float(obstructed / total)


def _unreadable_assessment(
    *,
    media_id: str,
    preserved_original_path: str,
    reason: str,
    width: int = 0,
    height: int = 0,
) -> ImageQualityAssessment:
    return ImageQualityAssessment(
        media_id=media_id,
        status=QualityStatus.UNUSABLE,
        issues=[],
        blur_score=0.0,
        haze_score=1.0,
        width=width,
        height=height,
        brightness_score=0.0,
        contrast_score=0.0,
        obstruction_score=1.0,
        requires_human_review=True,
        unusable_reason=reason,
        preserved_original_path=preserved_original_path,
        notes=reason,
    )


def assess_image_quality(
    image_path: Path | str,
    *,
    media_id: str | None = None,
    preserved_original_path: str | None = None,
    thresholds: QualityThresholdsConfig | None = None,
) -> ImageQualityAssessment:
    """Assess image readability, resolution, blur, brightness, contrast, haze, and obstruction.

    Uses an in-memory EXIF-normalized representation for analysis and never modifies
    the source file on disk. Failed, empty, missing, or corrupted reads are always
    classified as `unusable` with `requires_human_review=True`.
    """
    cfg = thresholds or QualityThresholdsConfig()
    path = Path(image_path)
    resolved_media_id = media_id or f"media_{path.stem or 'unknown'}"
    preserved_ref = preserved_original_path or str(path)

    if not path.exists():
        return _unreadable_assessment(
            media_id=resolved_media_id,
            preserved_original_path=preserved_ref,
            reason=f"Image file not found: {path}",
        )
    if not path.is_file():
        return _unreadable_assessment(
            media_id=resolved_media_id,
            preserved_original_path=preserved_ref,
            reason=f"Image path is not a regular file: {path}",
        )
    if path.stat().st_size == 0:
        return _unreadable_assessment(
            media_id=resolved_media_id,
            preserved_original_path=preserved_ref,
            reason="Image file is empty (0 bytes).",
        )

    try:
        with Image.open(path) as probe:
            probe.verify()
        with Image.open(path) as img:
            img.load()
            normalized = ImageOps.exif_transpose(img)
            width, height = normalized.size
            if width <= 0 or height <= 0:
                return _unreadable_assessment(
                    media_id=resolved_media_id,
                    preserved_original_path=preserved_ref,
                    reason=f"Invalid image dimensions: {width}x{height}.",
                )
            rgb_img = normalized.convert("RGB")
            rgb_array = np.asarray(rgb_img, dtype=np.uint8)
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        return _unreadable_assessment(
            media_id=resolved_media_id,
            preserved_original_path=preserved_ref,
            reason=f"Unreadable, corrupted, or unsupported image file: {exc}",
        )

    if rgb_array.size == 0 or rgb_array.ndim != 3:
        return _unreadable_assessment(
            media_id=resolved_media_id,
            preserved_original_path=preserved_ref,
            reason="Decoded image produced an empty or invalid pixel buffer.",
        )

    gray_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray_array, cv2.CV_64F).var())
    brightness_score = float(np.mean(gray_array))
    contrast_score = float(np.std(gray_array))
    haze_score = _compute_haze_score(rgb_array, gray_array, brightness_score)
    obstruction_score = _compute_obstruction_score(gray_array)

    issues: list[QualityIssue] = []
    unusable_reasons: list[str] = []
    uncertain_reasons: list[str] = []

    def _add_issue(issue: QualityIssue) -> None:
        if issue not in issues:
            issues.append(issue)

    # 1. Resolution checks
    if width < cfg.unusable_min_width_px or height < cfg.unusable_min_height_px:
        _add_issue(QualityIssue.LOW_RESOLUTION)
        unusable_reasons.append(
            f"Resolution {width}x{height} below unusable minimum "
            f"{cfg.unusable_min_width_px}x{cfg.unusable_min_height_px}"
        )
    elif width < cfg.min_width_px or height < cfg.min_height_px:
        _add_issue(QualityIssue.LOW_RESOLUTION)
        uncertain_reasons.append(
            f"Resolution {width}x{height} below recommended {cfg.min_width_px}x{cfg.min_height_px}"
        )

    # 2. Sharpness / blur checks
    if blur_score < cfg.unusable_blur_laplacian_var:
        _add_issue(QualityIssue.BLUR)
        unusable_reasons.append(
            f"Severe blur (Laplacian variance {blur_score:.2f} < {cfg.unusable_blur_laplacian_var:.2f})"
        )
    elif blur_score < cfg.min_blur_laplacian_var:
        _add_issue(QualityIssue.BLUR)
        uncertain_reasons.append(
            f"Moderate blur (Laplacian variance {blur_score:.2f} < {cfg.min_blur_laplacian_var:.2f})"
        )

    # 3. Brightness / exposure checks
    if brightness_score < cfg.unusable_min_brightness:
        _add_issue(QualityIssue.POOR_LIGHTING)
        unusable_reasons.append(
            f"Severely underexposed/dark (mean brightness {brightness_score:.1f} < {cfg.unusable_min_brightness:.1f})"
        )
    elif brightness_score > cfg.unusable_max_brightness:
        _add_issue(QualityIssue.POOR_LIGHTING)
        unusable_reasons.append(
            f"Severely overexposed (mean brightness {brightness_score:.1f} > {cfg.unusable_max_brightness:.1f})"
        )
    elif brightness_score < cfg.min_brightness or brightness_score > cfg.max_brightness:
        _add_issue(QualityIssue.POOR_LIGHTING)
        uncertain_reasons.append(
            f"Suboptimal exposure (mean brightness {brightness_score:.1f} outside "
            f"[{cfg.min_brightness:.1f}, {cfg.max_brightness:.1f}])"
        )

    # 4. Contrast and haze checks
    if contrast_score < cfg.unusable_contrast_std:
        _add_issue(QualityIssue.HAZE)
        unusable_reasons.append(
            f"Extremely low contrast (std {contrast_score:.2f} < {cfg.unusable_contrast_std:.2f})"
        )
    elif haze_score > cfg.unusable_haze_score:
        _add_issue(QualityIssue.HAZE)
        unusable_reasons.append(
            f"Severe haze/washout (haze score {haze_score:.2f} > {cfg.unusable_haze_score:.2f})"
        )
    elif contrast_score < cfg.min_contrast_std or haze_score > cfg.max_haze_score:
        _add_issue(QualityIssue.HAZE)
        uncertain_reasons.append(
            f"Low contrast/haze indicator (contrast std {contrast_score:.2f}, haze {haze_score:.2f})"
        )

    # 5. Obstruction / featureless region heuristic
    if obstruction_score >= cfg.unusable_obstruction_ratio:
        _add_issue(QualityIssue.OBSTRUCTION)
        unusable_reasons.append(
            f"Widespread featureless/obstructed region ({obstruction_score:.0%} >= {cfg.unusable_obstruction_ratio:.0%})"
        )
    elif obstruction_score >= cfg.max_obstruction_ratio:
        _add_issue(QualityIssue.OBSTRUCTION)
        uncertain_reasons.append(
            f"Partial featureless/obstructed region ({obstruction_score:.0%} >= {cfg.max_obstruction_ratio:.0%})"
        )

    if unusable_reasons or len(issues) >= cfg.max_uncertain_issues_before_unusable:
        status = QualityStatus.UNUSABLE
        requires_human_review = True
        unusable_reason = (
            "; ".join(unusable_reasons)
            if unusable_reasons
            else f"Multiple compounding quality issues ({', '.join(i.value for i in issues)})"
        )
        notes = f"Unusable image: {unusable_reason}. Do not interpret as no damage."
    elif uncertain_reasons:
        status = QualityStatus.UNCERTAIN
        requires_human_review = True
        unusable_reason = None
        notes = f"Uncertain image quality ({'; '.join(uncertain_reasons)}); human review required."
    else:
        status = QualityStatus.ANALYSABLE
        requires_human_review = False
        unusable_reason = None
        notes = "Provisional quality checks passed; suitable for AI-assisted review."

    return ImageQualityAssessment(
        media_id=resolved_media_id,
        status=status,
        issues=issues,
        blur_score=blur_score,
        haze_score=haze_score,
        width=width,
        height=height,
        brightness_score=brightness_score,
        contrast_score=contrast_score,
        obstruction_score=obstruction_score,
        requires_human_review=requires_human_review,
        unusable_reason=unusable_reason,
        preserved_original_path=preserved_ref,
        notes=notes,
    )


def create_unusable_assessment_placeholder(
    media: MediaRecord,
    quality: ImageQualityAssessment,
    *,
    assessment_id: str | None = None,
) -> ImageDamageAssessment:
    """Create a skipped downstream assessment placeholder for an unusable image.

    Enforces the core safety rule that an unusable image carries no building or
    road observations and is never converted into a zero-damage finding.
    """
    if quality.status != QualityStatus.UNUSABLE:
        raise ValueError(
            "Placeholder can only be created when quality.status == QualityStatus.UNUSABLE."
        )
    reason = (
        quality.unusable_reason
        or quality.notes
        or "Image classified as unusable; AI damage assessment withheld."
    )
    return ImageDamageAssessment(
        assessment_id=assessment_id or f"assess_unusable_{uuid.uuid4().hex[:12]}",
        media_id=media.media_id,
        location_code=media.location_code,
        quality=quality,
        building_damage=None,
        road_damage=None,
        detections=[],
        model_name=None,
        assessment_skipped_reason=reason,
        human_review_required=True,
        human_review_reasons=[f"Image classified as unusable: {reason}"],
        error_message=None,
    )
