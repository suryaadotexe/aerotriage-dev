"""Image quality safeguards, original-media ingestion, and video frame extraction."""

from processing.image_ingestion import (
    CorruptedMediaError,
    FileSizeLimitError,
    ImageDimensionsError,
    ImageIngestionError,
    IngestedImageResult,
    UnsafePathError,
    UnsupportedMediaError,
    ingest_image,
)
from processing.image_quality import (
    assess_image_quality,
    create_unusable_assessment_placeholder,
)
from processing.video_processing import (
    ExtractedFrameResult,
    VideoExtractionResult,
    VideoMetadata,
    VideoProcessingError,
    extract_video_metadata,
    process_video_for_frames,
)

__all__ = [
    "CorruptedMediaError",
    "ExtractedFrameResult",
    "FileSizeLimitError",
    "ImageDimensionsError",
    "ImageIngestionError",
    "IngestedImageResult",
    "UnsafePathError",
    "UnsupportedMediaError",
    "VideoExtractionResult",
    "VideoMetadata",
    "VideoProcessingError",
    "assess_image_quality",
    "create_unusable_assessment_placeholder",
    "extract_video_metadata",
    "ingest_image",
    "process_video_for_frames",
]
