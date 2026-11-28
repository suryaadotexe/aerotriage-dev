"""Optional, capability-verified Roboflow object-detection client.

Roboflow remains disabled unless BOTH credentials (`ROBOFLOW_API_KEY`,
`ROBOFLOW_MODEL_ID`) AND an explicit verified damage class mapping
(`ROBOFLOW_VERIFIED_CLASSES`) are configured. Generic building or road object
detectors are never assumed to detect structural or road damage.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Literal

from inference_sdk import InferenceHTTPClient
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from config import AppConfig, load_config
from schemas import BoundingBoxDetection, DamageDomain


class RoboflowAssessmentResult(BaseModel):
    """Outcome of optional Roboflow detection run."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "disabled", "failed"]
    detections: list[BoundingBoxDetection] = Field(default_factory=list)
    ignored_labels: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    reason: str = ""
    error_message: str | None = None


def _sanitize_error(message: str, api_key: str) -> str:
    if api_key and len(api_key) >= 4:
        return message.replace(api_key, "[REDACTED]")
    return message


def _prediction_to_box(
    pred: dict[str, Any],
    *,
    domain: DamageDomain,
    label: str,
) -> BoundingBoxDetection:
    """Convert a Roboflow prediction dict into a validated BoundingBoxDetection."""
    if not isinstance(pred.get("confidence"), (int, float)):
        raise ValueError("Missing or non-numeric prediction confidence.")
    confidence = float(pred["confidence"])

    if all(k in pred for k in ("x_min", "y_min", "x_max", "y_max")):
        x_min = float(pred["x_min"])
        y_min = float(pred["y_min"])
        x_max = float(pred["x_max"])
        y_max = float(pred["y_max"])
    elif all(k in pred for k in ("x", "y", "width", "height")):
        cx = float(pred["x"])
        cy = float(pred["y"])
        w = float(pred["width"])
        h = float(pred["height"])
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"Non-positive bounding box size: width={w}, height={h}")
        x_min = cx - (w / 2.0)
        y_min = cy - (h / 2.0)
        x_max = cx + (w / 2.0)
        y_max = cy + (h / 2.0)
    else:
        raise ValueError("Prediction missing bounding box coordinates.")

    if x_min < 0.0 or y_min < 0.0:
        raise ValueError(f"Negative bounding box origin ({x_min}, {y_min}) rejected.")

    return BoundingBoxDetection(
        detection_id=f"rf_{uuid.uuid4().hex[:12]}",
        domain=domain,
        label=label,
        confidence=confidence,
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        provider="roboflow",
    )


class RoboflowClient:
    """Capability-gated wrapper around `inference_sdk.InferenceHTTPClient`."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        sdk_client: Any | None = None,
    ) -> None:
        self.config = config or load_config()
        self._sdk_client = sdk_client

    def _get_client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client
        return InferenceHTTPClient(
            api_url=self.config.roboflow_api_url,
            api_key=self.config.roboflow_api_key,
        )

    def detect_damage(self, image_path: Path | str) -> RoboflowAssessmentResult:
        """Run Roboflow inference only if credentials and verified damage classes exist."""
        if not self.config.has_roboflow_credentials:
            return RoboflowAssessmentResult(
                status="disabled",
                reason=(
                    "Roboflow disabled: ROBOFLOW_API_KEY or ROBOFLOW_MODEL_ID is not "
                    "configured. Continuing with Gemini-only assessment."
                ),
            )

        if not self.config.roboflow_verified_class_map:
            return RoboflowAssessmentResult(
                status="disabled",
                reason=(
                    "Roboflow disabled: ROBOFLOW_VERIFIED_CLASSES is empty; model classes "
                    "have not been verified to represent building or road damage."
                ),
            )

        src = Path(image_path)
        if not src.exists() or not src.is_file():
            return RoboflowAssessmentResult(
                status="failed",
                reason="Image file missing for Roboflow inference.",
                error_message=f"Image file not found: {src}",
            )

        client = self._get_client()
        try:
            raw_result = client.infer(str(src), model_id=self.config.roboflow_model_id)
        except Exception as exc:
            safe_err = _sanitize_error(str(exc), self.config.roboflow_api_key)
            return RoboflowAssessmentResult(
                status="failed",
                reason="Roboflow inference failed; Gemini-only assessment remains unaffected.",
                error_message=safe_err,
            )

        if not isinstance(raw_result, dict) or not isinstance(
            raw_result.get("predictions"), list
        ):
            return RoboflowAssessmentResult(
                status="failed",
                reason="Roboflow returned an invalid payload without a 'predictions' list.",
                error_message="Malformed Roboflow response structure.",
            )

        detections: list[BoundingBoxDetection] = []
        ignored_labels: list[str] = []
        validation_errors: list[str] = []

        for pred in raw_result["predictions"]:
            if not isinstance(pred, dict):
                validation_errors.append("Skipped non-dict prediction entry.")
                continue
            raw_label = str(pred.get("class", "")).strip()
            if not raw_label:
                validation_errors.append("Skipped prediction without 'class' label.")
                continue

            mapped_domain = self.config.roboflow_verified_class_map.get(raw_label)
            if mapped_domain is None:
                if raw_label not in ignored_labels:
                    ignored_labels.append(raw_label)
                continue

            try:
                box = _prediction_to_box(
                    pred,
                    domain=DamageDomain(mapped_domain),
                    label=raw_label,
                )
                detections.append(box)
            except (ValidationError, ValueError, TypeError) as exc:
                validation_errors.append(f"Rejected invalid box for '{raw_label}': {exc}")

        return RoboflowAssessmentResult(
            status="completed",
            detections=detections,
            ignored_labels=ignored_labels,
            validation_errors=validation_errors,
            reason=(
                f"Roboflow completed ({len(detections)} verified detection(s), "
                f"{len(ignored_labels)} unmapped label(s) ignored, "
                f"{len(validation_errors)} invalid box(es) rejected)."
            ),
        )
