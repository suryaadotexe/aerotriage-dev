"""Unit tests for controlled image ingestion, preservation, and safety checks."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, features

from config import AppConfig, IngestionConfig, load_config
from data.sample_odisha import SIMULATED_LOCATIONS, seed_simulated_sample_data
from db.database import (
    OverwriteProtectionError,
    RecordNotFoundError,
    get_latest_quality_assessment,
    get_media_record,
    init_database,
    list_assessments_for_location,
    list_media_for_location,
    save_location,
)
from processing.image_ingestion import (
    CorruptedMediaError,
    FileSizeLimitError,
    ImageDimensionsError,
    UnsafePathError,
    UnsupportedMediaError,
    ingest_image,
)
from schemas import DataOrigin, LocationRecord, QualityStatus


def _make_textured_image_bytes(
    fmt: str, *, width: int = 640, height: int = 640, dark: bool = False
) -> bytes:
    if dark:
        arr = np.full((height, width, 3), 4, dtype=np.uint8)
    else:
        rng = np.random.default_rng(11)
        arr = rng.integers(30, 220, size=(height, width, 3), dtype=np.uint8)
        for step in range(0, width, 32):
            cv2.line(arr, (step, 0), (step, height - 1), (10, 10, 10), 2)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def _setup_env(tmp_path: Path) -> tuple[AppConfig, Path]:
    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path)
    db_file = init_database(config=cfg)
    save_location(
        LocationRecord(
            location_code="ODI-UPL-10",
            area_name="Uploaded Test Ward",
            district="Puri",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    return cfg, db_file


def test_successful_jpeg_png_and_webp_ingestion_preserves_originals(
    tmp_path: Path,
) -> None:
    cfg, db_file = _setup_env(tmp_path)

    jpeg_bytes = _make_textured_image_bytes("JPEG")
    png_bytes = _make_textured_image_bytes("PNG")

    res_jpg = ingest_image(
        location_code="ODI-UPL-10",
        raw_bytes=jpeg_bytes,
        original_filename="drone_pass.jpg",
        config=cfg,
        db_path=db_file,
    )
    res_png = ingest_image(
        location_code="ODI-UPL-10",
        raw_bytes=png_bytes,
        original_filename="drone_pass.png",
        config=cfg,
        db_path=db_file,
    )

    assert res_jpg.detected_format == "JPEG"
    assert res_jpg.media.origin == DataOrigin.UPLOADED
    assert res_jpg.media.original_filename == "drone_pass.jpg"
    assert res_jpg.sha256 == hashlib.sha256(jpeg_bytes).hexdigest()
    assert Path(res_jpg.media.preserved_original_path).read_bytes() == jpeg_bytes

    assert res_png.detected_format == "PNG"
    assert Path(res_png.media.preserved_original_path).read_bytes() == png_bytes

    persisted_media = get_media_record(res_jpg.media.media_id, db_file)
    assert persisted_media is not None
    assert persisted_media.origin == DataOrigin.UPLOADED
    persisted_qual = get_latest_quality_assessment(res_jpg.media.media_id, db_file)
    assert persisted_qual is not None
    assert persisted_qual.status == QualityStatus.ANALYSABLE

    if features.check("webp"):
        webp_bytes = _make_textured_image_bytes("WEBP")
        res_webp = ingest_image(
            location_code="ODI-UPL-10",
            raw_bytes=webp_bytes,
            original_filename="drone_pass.webp",
            config=cfg,
            db_path=db_file,
        )
        assert res_webp.detected_format == "WEBP"
        assert Path(res_webp.media.preserved_original_path).read_bytes() == webp_bytes

    # Multi-Picture Object (MPO) JPEG-backed container (e.g., DJI UAV cameras)
    mpo_buf = BytesIO()
    with Image.open(BytesIO(jpeg_bytes)) as primary, Image.open(BytesIO(jpeg_bytes)) as thumb:
        thumb.thumbnail((160, 120))
        primary.save(mpo_buf, format="MPO", save_all=True, append_images=[thumb])
    mpo_bytes = mpo_buf.getvalue()
    res_mpo = ingest_image(
        location_code="ODI-UPL-10",
        raw_bytes=mpo_bytes,
        original_filename="dji_uav_capture.jpg",
        config=cfg,
        db_path=db_file,
    )
    assert res_mpo.detected_format == "JPEG"
    assert Path(res_mpo.media.preserved_original_path).read_bytes() == mpo_bytes


def test_duplicate_filenames_produce_unique_preserved_paths(tmp_path: Path) -> None:
    cfg, db_file = _setup_env(tmp_path)
    src = tmp_path / "capture.jpg"
    src.write_bytes(_make_textured_image_bytes("JPEG"))

    first = ingest_image(
        location_code="ODI-UPL-10",
        source_path=src,
        config=cfg,
        db_path=db_file,
    )
    second = ingest_image(
        location_code="ODI-UPL-10",
        source_path=src,
        config=cfg,
        db_path=db_file,
    )

    assert first.media.media_id != second.media.media_id
    assert first.media.original_filename == "capture.jpg"
    assert second.media.original_filename == "capture.jpg"
    assert first.media.preserved_original_path != second.media.preserved_original_path
    assert Path(first.media.preserved_original_path).exists()
    assert Path(second.media.preserved_original_path).exists()
    assert len(list_media_for_location("ODI-UPL-10", db_file)) == 2


def test_unusable_ingested_image_persists_skipped_placeholder(tmp_path: Path) -> None:
    cfg, db_file = _setup_env(tmp_path)
    dark_bytes = _make_textured_image_bytes("PNG", dark=True)

    res = ingest_image(
        location_code="ODI-UPL-10",
        raw_bytes=dark_bytes,
        original_filename="night_frame.png",
        config=cfg,
        db_path=db_file,
    )

    assert res.quality.status == QualityStatus.UNUSABLE
    assert res.unusable_placeholder is not None
    assert res.unusable_placeholder.building_damage is None
    assert res.unusable_placeholder.road_damage is None
    assert res.unusable_placeholder.human_review_required is True

    assessments = list_assessments_for_location("ODI-UPL-10", db_file)
    assert len(assessments) == 1
    assert assessments[0].assessment_skipped_reason is not None


def test_ingestion_rejects_invalid_content_unsupported_oversized_and_unsafe_paths(
    tmp_path: Path,
) -> None:
    cfg, db_file = _setup_env(tmp_path)

    # Invalid content disguised with .jpg extension
    fake_jpg = tmp_path / "fake.jpg"
    fake_jpg.write_bytes(b"this is definitely not a jpeg image")
    with pytest.raises(CorruptedMediaError):
        ingest_image(
            location_code="ODI-UPL-10",
            source_path=fake_jpg,
            config=cfg,
            db_path=db_file,
        )

    # Unsupported format (valid BMP bytes)
    bmp_buf = BytesIO()
    Image.new("RGB", (600, 600), color=(100, 120, 140)).save(bmp_buf, format="BMP")
    with pytest.raises(UnsupportedMediaError):
        ingest_image(
            location_code="ODI-UPL-10",
            raw_bytes=bmp_buf.getvalue(),
            original_filename="valid_bmp_disguised.jpg",
            config=cfg,
            db_path=db_file,
        )

    # Oversized file
    small_limit_cfg = cfg.model_copy(
        update={"ingestion": IngestionConfig(max_image_file_size_bytes=1024)}
    )
    with pytest.raises(FileSizeLimitError):
        ingest_image(
            location_code="ODI-UPL-10",
            raw_bytes=_make_textured_image_bytes("PNG"),
            original_filename="too_big.png",
            config=small_limit_cfg,
            db_path=db_file,
        )

    # Dimension limits
    dim_limit_cfg = cfg.model_copy(
        update={"ingestion": IngestionConfig(max_image_width_px=400, max_image_height_px=400)}
    )
    with pytest.raises(ImageDimensionsError):
        ingest_image(
            location_code="ODI-UPL-10",
            raw_bytes=_make_textured_image_bytes("PNG", width=600, height=600),
            original_filename="too_wide.png",
            config=dim_limit_cfg,
            db_path=db_file,
        )

    # Path traversal and unsafe filenames
    valid_png = _make_textured_image_bytes("PNG")
    for bad_name in ("../escape.png", "sub/evil.png", r"sub\evil.png", "C:evil.png", ""):
        with pytest.raises(UnsafePathError):
            ingest_image(
                location_code="ODI-UPL-10",
                raw_bytes=valid_png,
                original_filename=bad_name,
                config=cfg,
                db_path=db_file,
            )

    with pytest.raises(UnsafePathError):
        ingest_image(
            location_code="../ODI-EVIL",
            raw_bytes=valid_png,
            original_filename="ok.png",
            config=cfg,
            db_path=db_file,
        )

    # Missing source file
    with pytest.raises(FileNotFoundError):
        ingest_image(
            location_code="ODI-UPL-10",
            source_path=tmp_path / "missing.jpg",
            config=cfg,
            db_path=db_file,
        )


def test_ingestion_protects_simulated_and_missing_locations(tmp_path: Path) -> None:
    cfg, db_file = _setup_env(tmp_path)
    seed_simulated_sample_data(db_file)
    valid_png = _make_textured_image_bytes("PNG")

    with pytest.raises(OverwriteProtectionError):
        ingest_image(
            location_code=SIMULATED_LOCATIONS[0].location_code,
            raw_bytes=valid_png,
            original_filename="real_upload.png",
            config=cfg,
            db_path=db_file,
        )

    with pytest.raises(RecordNotFoundError):
        ingest_image(
            location_code="ODI-UNKNOWN-99",
            raw_bytes=valid_png,
            original_filename="orphan.png",
            config=cfg,
            db_path=db_file,
        )
