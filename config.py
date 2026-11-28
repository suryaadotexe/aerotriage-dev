"""Environment-driven configuration for AeroTriage Odisha.

Reads API credentials, model identifiers, storage paths, image quality thresholds,
and configurable heuristic scoring weights from environment variables (optionally
loaded from a local `.env` file). Never hardcodes API secrets.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator


PROJECT_ROOT = Path(__file__).resolve().parent


class ScoringWeightsConfig(BaseModel):
    """Configurable heuristic weights for damage severity and relief priority.

    Strictly limited to MVP scope (building damage and road damage only).
    Flood and agricultural/crop components are intentionally excluded.
    Default weights are configurable design assumptions and are NOT scientifically
    validated.
    """

    model_config = ConfigDict(extra="forbid")

    # Severity aggregation weights (must sum to > 0; normalized at evaluation time)
    building_severity_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    road_severity_weight: float = Field(default=0.45, ge=0.0, le=1.0)

    # Location-level relief priority weights (separate from raw damage severity)
    priority_building_weight: float = Field(default=0.40, ge=0.0, le=1.0)
    priority_road_severity_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    priority_road_blockage_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    priority_evidence_reliability_weight: float = Field(default=0.10, ge=0.0, le=1.0)

    is_scientifically_validated: Literal[False] = False

    @property
    def priority_uncertainty_review_weight(self) -> float:
        """Backward-compatible alias for the evidence reliability/review weight."""
        return self.priority_evidence_reliability_weight

    @model_validator(mode="after")
    def validate_positive_weight_sums(self) -> "ScoringWeightsConfig":
        if self.building_severity_weight + self.road_severity_weight <= 0:
            raise ValueError(
                "At least one of building_severity_weight or road_severity_weight must be > 0."
            )
        priority_sum = (
            self.priority_building_weight
            + self.priority_road_severity_weight
            + self.priority_road_blockage_weight
            + self.priority_evidence_reliability_weight
        )
        if priority_sum <= 0:
            raise ValueError("Sum of relief priority weights must be > 0.")
        return self


class ReliefPriorityThresholdsConfig(BaseModel):
    """Configurable prototype thresholds mapping 0-100 priority score to tiers."""

    model_config = ConfigDict(extra="forbid")

    critical_min_score: float = Field(default=75.0, ge=0.0, le=100.0)
    high_min_score: float = Field(default=50.0, ge=0.0, le=100.0)
    medium_min_score: float = Field(default=25.0, ge=0.0, le=100.0)
    min_analysable_evidence: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_ordered_thresholds(self) -> "ReliefPriorityThresholdsConfig":
        if not (self.critical_min_score >= self.high_min_score >= self.medium_min_score):
            raise ValueError(
                "Priority tier thresholds must satisfy critical_min_score >= high_min_score >= medium_min_score."
            )
        return self


class QualityThresholdsConfig(BaseModel):
    """Configurable provisional thresholds for Pillow/OpenCV image quality safeguards.

    NOTE: These thresholds are provisional engineering heuristics and are NOT
    scientifically validated for post-cyclone aerial imagery.
    """

    model_config = ConfigDict(extra="forbid")

    min_width_px: int = Field(default=512, ge=64)
    min_height_px: int = Field(default=512, ge=64)
    unusable_min_width_px: int = Field(default=256, ge=32)
    unusable_min_height_px: int = Field(default=256, ge=32)

    min_blur_laplacian_var: float = Field(default=80.0, ge=0.0)
    unusable_blur_laplacian_var: float = Field(default=30.0, ge=0.0)

    max_haze_score: float = Field(default=0.65, ge=0.0, le=1.0)
    unusable_haze_score: float = Field(default=0.85, ge=0.0, le=1.0)

    min_brightness: float = Field(default=35.0, ge=0.0, le=255.0)
    max_brightness: float = Field(default=230.0, ge=0.0, le=255.0)
    unusable_min_brightness: float = Field(default=15.0, ge=0.0, le=255.0)
    unusable_max_brightness: float = Field(default=245.0, ge=0.0, le=255.0)

    min_contrast_std: float = Field(default=22.0, ge=0.0)
    unusable_contrast_std: float = Field(default=8.0, ge=0.0)

    max_obstruction_ratio: float = Field(default=0.45, ge=0.0, le=1.0)
    unusable_obstruction_ratio: float = Field(default=0.75, ge=0.0, le=1.0)

    max_uncertain_issues_before_unusable: int = Field(default=3, ge=1)


class IngestionConfig(BaseModel):
    """Configurable validation limits for original image ingestion."""

    model_config = ConfigDict(extra="forbid")

    supported_image_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP")
    max_image_file_size_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)
    max_image_width_px: int = Field(default=12000, ge=64)
    max_image_height_px: int = Field(default=12000, ge=64)
    max_image_pixels: int = Field(default=80_000_000, ge=4096)


class VideoProcessingConfig(BaseModel):
    """Configurable limits and sampling parameters for OpenCV video frame extraction."""

    model_config = ConfigDict(extra="forbid")

    supported_video_extensions: tuple[str, ...] = (
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".webm",
    )
    max_video_file_size_bytes: int = Field(default=200 * 1024 * 1024, ge=1024)
    max_video_duration_seconds: float = Field(default=600.0, gt=0.0)
    sampling_interval_seconds: float = Field(default=2.0, gt=0.0)
    max_extracted_frames: int = Field(default=12, ge=1, le=200)
    extracted_frames_subdir: str = Field(default="extracted_frames", min_length=1)
    frame_image_format: Literal["PNG", "JPEG"] = "PNG"


class MapConfig(BaseModel):
    """Configurable Odisha map extent, tile settings, and aggregation safeguards."""

    model_config = ConfigDict(extra="forbid")

    default_center_lat: float = Field(default=20.45, ge=-90.0, le=90.0)
    default_center_lon: float = Field(default=85.10, ge=-180.0, le=180.0)
    default_zoom: int = Field(default=7, ge=1, le=18)
    tile_name: str = Field(default="OpenStreetMap", min_length=1)
    tile_url: str | None = None
    tile_attribution: str = Field(
        default="© OpenStreetMap contributors", min_length=1
    )
    offline_fallback_enabled: bool = True
    min_points_for_heatmap: int = Field(default=5, ge=2)
    street_view_base_url: str = Field(
        default="https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=",
        min_length=1,
    )


class AppConfig(BaseModel):
    """Top-level application configuration loaded from environment variables."""

    model_config = ConfigDict(extra="forbid")

    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="")
    gemini_timeout_seconds: float = Field(default=30.0, gt=0.0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)
    gemini_retry_backoff_seconds: float = Field(default=1.0, ge=0.0, le=30.0)
    roboflow_api_key: str = Field(default="")
    roboflow_model_id: str = Field(default="")
    roboflow_api_url: str = Field(default="https://detect.roboflow.com")
    roboflow_verified_class_map: dict[str, Literal["building", "road"]] = Field(
        default_factory=dict
    )

    base_dir: Path = Field(default=PROJECT_ROOT)
    db_path: Path = Field(default=PROJECT_ROOT / "data" / "aerotriage.db")
    uploads_dir: Path = Field(default=PROJECT_ROOT / "data" / "uploads")
    frames_dir: Path = Field(
        default=PROJECT_ROOT / "data" / "uploads" / "extracted_frames"
    )

    scoring_weights: ScoringWeightsConfig = Field(default_factory=ScoringWeightsConfig)
    priority_thresholds: ReliefPriorityThresholdsConfig = Field(
        default_factory=ReliefPriorityThresholdsConfig
    )
    quality_thresholds: QualityThresholdsConfig = Field(
        default_factory=QualityThresholdsConfig
    )
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    video: VideoProcessingConfig = Field(default_factory=VideoProcessingConfig)
    map_config: MapConfig = Field(default_factory=MapConfig)

    @property
    def has_gemini_api_key(self) -> bool:
        """Return True when a non-placeholder GEMINI_API_KEY is present."""
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"

    @property
    def has_gemini_model(self) -> bool:
        """Return True when a non-placeholder GEMINI_MODEL is configured."""
        model = self.gemini_model.strip()
        return bool(model) and model not in {
            "your_verified_gemini_model_id",
            "your_gemini_model_here",
        }

    @property
    def has_roboflow_credentials(self) -> bool:
        """Return True when non-placeholder Roboflow credentials are configured."""
        key = self.roboflow_api_key.strip()
        model_id = self.roboflow_model_id.strip()
        return (
            bool(key)
            and key != "your_roboflow_api_key_here"
            and bool(model_id)
            and model_id != "your_workspace/your_model/version"
        )

    @property
    def is_roboflow_enabled(self) -> bool:
        """Return True only when Roboflow credentials AND verified damage class mappings exist."""
        return self.has_roboflow_credentials and bool(self.roboflow_verified_class_map)


def _parse_roboflow_class_map(raw_value: str | None) -> dict[str, Literal["building", "road"]]:
    """Parse `ROBOFLOW_VERIFIED_CLASSES` (e.g. `roof_damage:building,road_debris:road`)."""
    if not raw_value or not raw_value.strip():
        return {}
    mapping: dict[str, Literal["building", "road"]] = {}
    for pair in raw_value.split(","):
        item = pair.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                f"Invalid ROBOFLOW_VERIFIED_CLASSES entry '{item}'; expected 'class_label:building|road'."
            )
        label, domain = [part.strip() for part in item.split(":", 1)]
        lowered = domain.lower()
        if lowered not in {"building", "road"}:
            raise ValueError(
                f"Unsupported MVP domain '{domain}' in ROBOFLOW_VERIFIED_CLASSES; only 'building' or 'road' allowed."
            )
        if not label:
            raise ValueError("Empty class label in ROBOFLOW_VERIFIED_CLASSES.")
        mapping[label] = lowered  # type: ignore[assignment]
    return mapping


def _resolve_path(raw_value: str | None, default_path: Path, base_dir: Path) -> Path:
    if not raw_value or not raw_value.strip():
        return default_path
    candidate = Path(raw_value.strip())
    return candidate if candidate.is_absolute() else (base_dir / candidate)


def load_config(
    env_file: Path | str | None = None,
    *,
    base_dir: Path | None = None,
) -> AppConfig:
    """Load application configuration from environment variables and optional `.env`.

    Process environment variables take precedence over `.env` entries (`override=False`).
    """
    root = base_dir or PROJECT_ROOT
    env_override = os.getenv("AEROTRIAGE_ENV_FILE", "").strip()
    if env_file is not None:
        dotenv_target = Path(env_file)
    elif env_override:
        dotenv_target = Path(env_override)
    else:
        dotenv_target = root / ".env"
    if dotenv_target.exists():
        load_dotenv(dotenv_path=dotenv_target, override=False)

    db_path = _resolve_path(
        os.getenv("AEROTRIAGE_DB_PATH"),
        root / "data" / "aerotriage.db",
        root,
    )
    uploads_dir = _resolve_path(
        os.getenv("AEROTRIAGE_UPLOADS_DIR"),
        root / "data" / "uploads",
        root,
    )
    video_cfg = VideoProcessingConfig()
    frames_dir = _resolve_path(
        os.getenv("AEROTRIAGE_FRAMES_DIR"),
        uploads_dir / video_cfg.extracted_frames_subdir,
        root,
    )

    raw_timeout = os.getenv("GEMINI_TIMEOUT_SECONDS", "").strip()
    gemini_timeout = float(raw_timeout) if raw_timeout else 30.0
    raw_retries = os.getenv("GEMINI_MAX_RETRIES", "").strip()
    gemini_retries = int(raw_retries) if raw_retries else 2
    raw_backoff = os.getenv("GEMINI_RETRY_BACKOFF_SECONDS", "").strip()
    gemini_backoff = float(raw_backoff) if raw_backoff else 1.0
    rf_class_map = _parse_roboflow_class_map(os.getenv("ROBOFLOW_VERIFIED_CLASSES"))
    rf_api_url = (
        os.getenv("ROBOFLOW_API_URL", "https://detect.roboflow.com").strip()
        or "https://detect.roboflow.com"
    )
    map_tile_url = os.getenv("AEROTRIAGE_MAP_TILE_URL", "").strip() or None
    map_tile_attr = (
        os.getenv("AEROTRIAGE_MAP_TILE_ATTRIBUTION", "").strip()
        or "© OpenStreetMap contributors"
    )
    map_cfg = MapConfig(tile_url=map_tile_url, tile_attribution=map_tile_attr)

    return AppConfig(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "").strip(),
        gemini_timeout_seconds=gemini_timeout,
        gemini_max_retries=gemini_retries,
        gemini_retry_backoff_seconds=gemini_backoff,
        roboflow_api_key=os.getenv("ROBOFLOW_API_KEY", "").strip(),
        roboflow_model_id=os.getenv("ROBOFLOW_MODEL_ID", "").strip(),
        roboflow_api_url=rf_api_url,
        roboflow_verified_class_map=rf_class_map,
        base_dir=root,
        db_path=db_path,
        uploads_dir=uploads_dir,
        frames_dir=frames_dir,
        video=video_cfg,
        map_config=map_cfg,
    )
