"""Unit tests for Pillow/OpenCV image quality assessment safeguards."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from config import QualityThresholdsConfig
from processing.image_quality import (
    assess_image_quality,
    create_unusable_assessment_placeholder,
)
from schemas import (
    DataOrigin,
    ImageQualityAssessment,
    MediaRecord,
    QualityIssue,
    QualityStatus,
)


def _generate_sharp_textured_image(
    path: Path, *, width: int = 640, height: int = 640
) -> Path:
    """Create a deterministic high-contrast geometric/textured RGB image."""
    rng = np.random.default_rng(42)
    base = rng.integers(30, 220, size=(height, width, 3), dtype=np.uint8)
    # Add crisp grid lines simulating roof edges and road corridors
    for y in range(0, height, 32):
        cv2.line(base, (0, y), (width - 1, y), (15, 15, 15), 2)
    for x in range(0, width, 32):
        cv2.line(base, (x, 0), (x, height - 1), (240, 240, 240), 2)
    Image.fromarray(base, mode="RGB").save(path, format="PNG")
    return path


def test_clear_sufficiently_large_image_is_analysable(tmp_path: Path) -> None:
    img_path = _generate_sharp_textured_image(tmp_path / "clear.png", width=640, height=640)
    result = assess_image_quality(img_path, media_id="m-clear")

    assert result.status == QualityStatus.ANALYSABLE
    assert result.issues == []
    assert result.requires_human_review is False
    assert result.unusable_reason is None
    assert result.width == 640
    assert result.height == 640
    assert result.blur_score >= 80.0
    assert result.contrast_score is not None and result.contrast_score >= 22.0


def test_blurry_image_flagged_with_human_review(tmp_path: Path) -> None:
    clear_path = _generate_sharp_textured_image(tmp_path / "base.png")
    img = cv2.imread(str(clear_path))
    blurred = cv2.GaussianBlur(img, (41, 41), sigmaX=15.0)
    blur_path = tmp_path / "blurry.png"
    cv2.imwrite(str(blur_path), blurred)

    result = assess_image_quality(blur_path, media_id="m-blur")

    assert result.status in {QualityStatus.UNCERTAIN, QualityStatus.UNUSABLE}
    assert QualityIssue.BLUR in result.issues
    assert result.blur_score < 80.0
    assert result.requires_human_review is True


def test_very_dark_and_overexposed_images_classified_unusable(tmp_path: Path) -> None:
    dark = np.full((600, 600, 3), 5, dtype=np.uint8)
    dark_path = tmp_path / "dark.png"
    Image.fromarray(dark, mode="RGB").save(dark_path)

    dark_res = assess_image_quality(dark_path, media_id="m-dark")
    assert dark_res.status == QualityStatus.UNUSABLE
    assert QualityIssue.POOR_LIGHTING in dark_res.issues
    assert dark_res.requires_human_review is True
    assert dark_res.unusable_reason is not None

    bright = np.full((600, 600, 3), 252, dtype=np.uint8)
    bright_path = tmp_path / "bright.png"
    Image.fromarray(bright, mode="RGB").save(bright_path)

    bright_res = assess_image_quality(bright_path, media_id="m-bright")
    assert bright_res.status == QualityStatus.UNUSABLE
    assert QualityIssue.POOR_LIGHTING in bright_res.issues
    assert bright_res.requires_human_review is True
    assert bright_res.unusable_reason is not None


def test_low_resolution_image_classified_appropriately(tmp_path: Path) -> None:
    tiny_path = _generate_sharp_textured_image(tmp_path / "tiny.png", width=160, height=160)
    tiny_res = assess_image_quality(tiny_path, media_id="m-tiny")
    assert tiny_res.status == QualityStatus.UNUSABLE
    assert QualityIssue.LOW_RESOLUTION in tiny_res.issues
    assert tiny_res.requires_human_review is True

    mid_path = _generate_sharp_textured_image(tmp_path / "mid.png", width=384, height=384)
    mid_res = assess_image_quality(mid_path, media_id="m-mid")
    assert mid_res.status == QualityStatus.UNCERTAIN
    assert QualityIssue.LOW_RESOLUTION in mid_res.issues
    assert mid_res.requires_human_review is True


def test_low_contrast_hazy_image_detected(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    # Narrow high-floor intensity band simulating heavy haze washout
    hazy = rng.integers(170, 186, size=(600, 600, 3), dtype=np.uint8)
    hazy_path = tmp_path / "hazy.png"
    Image.fromarray(hazy, mode="RGB").save(hazy_path)

    res = assess_image_quality(hazy_path, media_id="m-haze")
    assert res.status in {QualityStatus.UNCERTAIN, QualityStatus.UNUSABLE}
    assert QualityIssue.HAZE in res.issues
    assert res.haze_score > 0.5
    assert res.contrast_score is not None and res.contrast_score < 22.0
    assert res.requires_human_review is True


def test_corrupted_empty_unsupported_missing_and_invalid_dimension_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corrupt_path = tmp_path / "corrupt.jpg"
    corrupt_path.write_bytes(b"\xff\xd8\xff\xe0not-valid-jpeg-data")

    empty_path = tmp_path / "empty.png"
    empty_path.write_bytes(b"")

    unsupported_path = tmp_path / "notes.txt"
    unsupported_path.write_text("plain text disguised as media", encoding="utf-8")

    missing_path = tmp_path / "does_not_exist.jpg"

    for bad_path in (corrupt_path, empty_path, unsupported_path, missing_path):
        res = assess_image_quality(bad_path)
        assert res.status == QualityStatus.UNUSABLE
        assert res.requires_human_review is True
        assert res.unusable_reason is not None and len(res.unusable_reason) > 0

    # Schema rejects zero dimensions unless status is UNUSABLE with unusable_reason
    with pytest.raises(ValidationError):
        ImageQualityAssessment(
            media_id="bad-dim",
            status=QualityStatus.ANALYSABLE,
            issues=[],
            blur_score=100.0,
            haze_score=0.1,
            width=0,
            height=512,
            brightness_score=120.0,
            obstruction_score=0.0,
            preserved_original_path="data/uploads/bad.jpg",
        )

    # Simulate an image decoder returning invalid (0, 0) dimensions
    class _ZeroDimImage:
        size = (0, 0)

        def __enter__(self) -> "_ZeroDimImage":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def verify(self) -> None:
            return None

        def load(self) -> None:
            return None

    valid_file = _generate_sharp_textured_image(tmp_path / "mock_zero.png")
    monkeypatch.setattr("processing.image_quality.Image.open", lambda *_a, **_kw: _ZeroDimImage())
    monkeypatch.setattr("processing.image_quality.ImageOps.exif_transpose", lambda img: img)
    zero_res = assess_image_quality(valid_file, media_id="m-zero")
    assert zero_res.status == QualityStatus.UNUSABLE
    assert zero_res.requires_human_review is True
    assert "Invalid image dimensions" in (zero_res.unusable_reason or "")


def test_unusable_placeholder_never_fabricates_damage_observations(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.jpg"
    empty_path.write_bytes(b"")
    quality = assess_image_quality(empty_path, media_id="m-empty", preserved_original_path=str(empty_path))

    media = MediaRecord(
        media_id="m-empty",
        location_code="ODI-UPL-99",
        original_filename="empty.jpg",
        preserved_original_path=str(empty_path),
        origin=DataOrigin.UPLOADED,
    )
    placeholder = create_unusable_assessment_placeholder(media, quality)

    assert placeholder.quality.status == QualityStatus.UNUSABLE
    assert placeholder.building_damage is None
    assert placeholder.road_damage is None
    assert placeholder.human_review_required is True
    assert placeholder.assessment_skipped_reason is not None
    assert "empty" in placeholder.assessment_skipped_reason.lower()


def test_configurable_thresholds_and_original_file_unmodified(tmp_path: Path) -> None:
    img_path = _generate_sharp_textured_image(tmp_path / "exif_orig.jpg", width=640, height=640)
    # Add EXIF Orientation tag (274 = 6) to verify original disk bytes stay intact
    img = Image.open(img_path)
    exif = img.getexif()
    exif[274] = 6
    jpg_path = tmp_path / "exif_test.jpg"
    img.save(jpg_path, format="JPEG", exif=exif.tobytes())
    before_bytes = jpg_path.read_bytes()

    strict_cfg = QualityThresholdsConfig(min_width_px=1000, min_height_px=1000)
    res = assess_image_quality(jpg_path, thresholds=strict_cfg)

    assert res.status == QualityStatus.UNCERTAIN
    assert QualityIssue.LOW_RESOLUTION in res.issues
    assert jpg_path.read_bytes() == before_bytes
