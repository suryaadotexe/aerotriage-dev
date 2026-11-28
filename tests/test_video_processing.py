"""Unit tests for OpenCV video validation, metadata extraction, and frame sampling."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from config import AppConfig, VideoProcessingConfig, load_config
from db.database import (
    get_latest_quality_assessment,
    get_media_record,
    init_database,
    list_media_for_location,
    save_location,
)
from processing.video_processing import (
    VideoProcessingError,
    extract_video_metadata,
    process_video_for_frames,
)
from schemas import DataOrigin, LocationRecord, QualityStatus


def _create_synthetic_avi(
    path: Path, *, width: int = 640, height: int = 640, fps: float = 5.0, num_frames: int = 20
) -> Path:
    """Create a synthetic textured MJPG AVI video; skip if OpenCV cannot encode."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        writer.release()
        pytest.skip("OpenCV MJPG VideoWriter backend unavailable in current environment.")

    rng = np.random.default_rng(99)
    try:
        for idx in range(num_frames):
            frame = rng.integers(30, 220, size=(height, width, 3), dtype=np.uint8)
            cv2.line(frame, (0, (idx * 25) % height), (width - 1, (idx * 25) % height), (15, 15, 15), 3)
            cv2.rectangle(frame, (80, 80), (width - 80, height - 80), (240, 240, 240), 2)
            writer.write(frame)
    finally:
        writer.release()

    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("Synthetic video writer produced an empty file.")
    return path


def _setup_env(tmp_path: Path) -> tuple[AppConfig, Path]:
    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path)
    db_file = init_database(config=cfg)
    save_location(
        LocationRecord(
            location_code="ODI-UPL-VID1",
            area_name="Uploaded Video Ward",
            district="Kendrapara",
            origin=DataOrigin.UPLOADED,
        ),
        db_file,
    )
    return cfg, db_file


def test_video_metadata_and_deterministic_frame_extraction(tmp_path: Path) -> None:
    cfg, db_file = _setup_env(tmp_path)
    cfg = cfg.model_copy(
        update={
            "video": VideoProcessingConfig(
                sampling_interval_seconds=1.0,
                max_extracted_frames=3,
            )
        }
    )

    video_path = _create_synthetic_avi(
        tmp_path / "survey_pass.avi", width=640, height=640, fps=5.0, num_frames=20
    )
    original_sha256 = hashlib.sha256(video_path.read_bytes()).hexdigest()

    meta = extract_video_metadata(video_path, video_config=cfg.video)
    assert meta.width == 640
    assert meta.height == 640
    assert meta.fps == pytest.approx(5.0, abs=0.5)
    assert meta.frame_count == 20
    assert meta.duration_seconds == pytest.approx(4.0, abs=0.5)

    result = process_video_for_frames(
        location_code="ODI-UPL-VID1",
        source_path=video_path,
        config=cfg,
        db_path=db_file,
    )

    # Original video preserved intact on disk and untouched at source
    assert video_path.exists()
    assert hashlib.sha256(video_path.read_bytes()).hexdigest() == original_sha256
    assert (
        hashlib.sha256(Path(result.video_media.preserved_original_path).read_bytes()).hexdigest()
        == original_sha256
    )

    # Sampling interval 1.0s @ 5fps -> step 5 frames: indices [0, 5, 10], capped at 3
    assert len(result.extracted_frames) == 3
    assert [f.frame_index for f in result.extracted_frames] == [0, 5, 10]
    assert [f.frame_timestamp_seconds for f in result.extracted_frames] == [0.0, 1.0, 2.0]

    # Unique frame paths in frames_dir and assessable by image-quality module
    frame_paths = [Path(f.media.preserved_original_path) for f in result.extracted_frames]
    assert len(set(frame_paths)) == 3
    for item in result.extracted_frames:
        assert Path(item.media.preserved_original_path).exists()
        assert Path(item.media.preserved_original_path).is_relative_to(cfg.frames_dir.resolve())
        assert item.media.source_video_path == result.video_media.preserved_original_path
        assert item.media.media_type == "video_frame"
        assert item.media.origin == DataOrigin.UPLOADED
        assert item.quality is not None
        assert item.quality.status == QualityStatus.ANALYSABLE
        assert get_media_record(item.media.media_id, db_file) is not None
        assert get_latest_quality_assessment(item.media.media_id, db_file) is not None

    # Persisted: 1 video record + 3 frame records
    assert len(list_media_for_location("ODI-UPL-VID1", db_file)) == 4
    assert "do not represent every moment" in result.sampling_note.lower()


def test_video_error_handling_and_resource_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, db_file = _setup_env(tmp_path)

    # Missing video
    with pytest.raises(FileNotFoundError):
        process_video_for_frames(
            location_code="ODI-UPL-VID1",
            source_path=tmp_path / "missing.mp4",
            config=cfg,
            db_path=db_file,
        )

    # Empty video
    empty_vid = tmp_path / "empty.mp4"
    empty_vid.write_bytes(b"")
    with pytest.raises(VideoProcessingError, match="empty"):
        extract_video_metadata(empty_vid, video_config=cfg.video)

    # Unsupported extension
    bad_ext = tmp_path / "archive.zip"
    bad_ext.write_bytes(b"PK\x03\x04fake")
    with pytest.raises(VideoProcessingError, match="Unsupported video extension"):
        extract_video_metadata(bad_ext, video_config=cfg.video)

    # Corrupted video bytes with valid extension
    corrupt_vid = tmp_path / "corrupt.mp4"
    corrupt_vid.write_bytes(b"corrupted video payload bytes")
    with pytest.raises(VideoProcessingError):
        extract_video_metadata(corrupt_vid, video_config=cfg.video)

    # Verify cv2.VideoCapture.release() is called even when capture yields 0 frames
    release_calls = 0

    class _ZeroFrameCapture:
        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 0.0
            return 10.0

        def read(self) -> tuple[bool, None]:
            return False, None

        def release(self) -> None:
            nonlocal release_calls
            release_calls += 1

    valid_dummy = tmp_path / "zero_frames.avi"
    valid_dummy.write_bytes(b"RIFF0000AVI ")
    monkeypatch.setattr(
        "processing.video_processing.cv2.VideoCapture", lambda *_a: _ZeroFrameCapture()
    )
    with pytest.raises(VideoProcessingError, match="zero decodable frames"):
        extract_video_metadata(valid_dummy, video_config=cfg.video)
    assert release_calls == 1
