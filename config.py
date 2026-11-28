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
    Default weights are configurable heuristics and are NOT scientifically validated.
    """

    model_config = ConfigDict(extra="forbid")

    # Severity aggregation weights (must sum to > 0)
    building_severity_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    road_severity_weight: float = Field(default=0.45, ge=0.0, le=1.0)

    # Location-level relief priority weights (separate from raw damage severity)
    priority_building_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    priority_road_blockage_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    priority_uncertainty_review_weight: float = Field(default=0.20, ge=0.0, le=1.0)

    is_scientifically_validated: Literal[False] = False

    @model_validator(mode="after")
    def validate_positive_weight_sums(self) -> "ScoringWeightsConfig":
        if self.building_severity_weight + self.road_severity_weight <= 0:
            raise ValueError(
                "At least one of building_severity_weight or road_severity_weight must be > 0."
            )
        priority_sum = (
            self.priority_building_weight
            + self.priority_road_blockage_weight
            + self.priority_uncertainty_review_weight
        )
        if priority_sum <= 0:
            raise ValueError("Sum of relief priority weights must be > 0.")
        return self


class QualityThresholdsConfig(BaseModel):
    """Configurable thresholds for Pillow/OpenCV image quality safeguards."""

    model_config = ConfigDict(extra="forbid")

    min_width_px: int = Field(default=512, ge=64)
    min_height_px: int = Field(default=512, ge=64)
    min_blur_laplacian_var: float = Field(default=80.0, ge=0.0)
    max_haze_score: float = Field(default=0.65, ge=0.0, le=1.0)
    min_brightness: float = Field(default=35.0, ge=0.0, le=255.0)
    max_brightness: float = Field(default=230.0, ge=0.0, le=255.0)
    max_obstruction_ratio: float = Field(default=0.45, ge=0.0, le=1.0)


class AppConfig(BaseModel):
    """Top-level application configuration loaded from environment variables."""

    model_config = ConfigDict(extra="forbid")

    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="")
    roboflow_api_key: str = Field(default="")
    roboflow_model_id: str = Field(default="")

    base_dir: Path = Field(default=PROJECT_ROOT)
    db_path: Path = Field(default=PROJECT_ROOT / "data" / "aerotriage.db")
    uploads_dir: Path = Field(default=PROJECT_ROOT / "data" / "uploads")

    scoring_weights: ScoringWeightsConfig = Field(default_factory=ScoringWeightsConfig)
    quality_thresholds: QualityThresholdsConfig = Field(
        default_factory=QualityThresholdsConfig
    )

    @property
    def has_gemini_api_key(self) -> bool:
        """Return True when a non-placeholder GEMINI_API_KEY is present."""
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"

    @property
    def has_gemini_model(self) -> bool:
        """Return True when GEMINI_MODEL is configured."""
        return bool(self.gemini_model.strip())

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
    dotenv_target = Path(env_file) if env_file is not None else (root / ".env")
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

    return AppConfig(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "").strip(),
        roboflow_api_key=os.getenv("ROBOFLOW_API_KEY", "").strip(),
        roboflow_model_id=os.getenv("ROBOFLOW_MODEL_ID", "").strip(),
        base_dir=root,
        db_path=db_path,
        uploads_dir=uploads_dir,
    )
