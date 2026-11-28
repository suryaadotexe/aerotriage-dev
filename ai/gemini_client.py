"""Gemini API multimodal client with strict Pydantic validation and error handling."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ai.prompts import SYSTEM_INSTRUCTION, build_assessment_prompt
from config import AppConfig, load_config
from schemas import (
    BuildingDamageObservation,
    ImageQualityAssessment,
    RoadDamageObservation,
)

_FORMAT_TO_MIME: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}


class GeminiClientError(Exception):
    """Base error for Gemini configuration, API, and validation failures."""


class GeminiConfigurationError(GeminiClientError):
    """Raised when GEMINI_API_KEY or GEMINI_MODEL is missing or placeholder."""


class GeminiAuthError(GeminiClientError):
    """Raised on authentication/authorization failure (HTTP 401/403)."""


class GeminiRateLimitError(GeminiClientError):
    """Raised when the Gemini API returns HTTP 429 rate limiting."""


class GeminiTimeoutError(GeminiClientError):
    """Raised when a Gemini request times out."""


class GeminiAPIError(GeminiClientError):
    """Raised on general Gemini transport or server errors."""


class GeminiValidationError(GeminiClientError):
    """Raised when Gemini returns empty, malformed JSON, or schema-invalid output."""


class GeminiAssessmentPayload(BaseModel):
    """Structured JSON output contract reusing project Building/Road schemas."""

    model_config = ConfigDict(extra="forbid")

    building_damage: BuildingDamageObservation
    road_damage: RoadDamageObservation
    overall_limitations: str = Field(default="")
    human_review_recommended: bool = Field(default=False)

    @model_validator(mode="after")
    def validate_observation_statuses(self) -> "GeminiAssessmentPayload":
        for name, obs in (
            ("building_damage", self.building_damage),
            ("road_damage", self.road_damage),
        ):
            if obs.observation_status not in {"observed", "not_observed", "uncertain"}:
                raise ValueError(
                    f"{name}.observation_status must be 'observed', 'not_observed', or 'uncertain'."
                )
            if obs.observation_status == "observed" and not obs.observed:
                raise ValueError(
                    f"{name}.observed must be True when observation_status is 'observed'."
                )
            if obs.observation_status == "not_observed" and obs.observed:
                raise ValueError(
                    f"{name}.observed must be False when observation_status is 'not_observed'."
                )
        return self


def _sanitize_error_message(message: str, api_key: str) -> str:
    cleaned = message
    if api_key and len(api_key) >= 4:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    return cleaned


def _detect_mime_type(image_bytes: bytes) -> str:
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise GeminiValidationError(
            f"Cannot decode image bytes before Gemini upload: {exc}"
        ) from exc

    mime = _FORMAT_TO_MIME.get(fmt)
    if not mime:
        raise GeminiValidationError(
            f"Unsupported image format '{fmt or 'unknown'}' for Gemini assessment."
        )
    return mime


def _extract_response_text(response: Any) -> str:
    if response is None:
        raise GeminiValidationError("Gemini returned an empty (None) response.")
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    # Fallback inspection of candidates if `.text` is empty
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        collected = [
            getattr(part, "text", "")
            for part in parts
            if isinstance(getattr(part, "text", None), str)
        ]
        joined = "".join(collected).strip()
        if joined:
            return joined

    raise GeminiValidationError("Gemini returned an empty response body.")


class GeminiClient:
    """Modular Gemini API client using `google-genai` with strict Pydantic validation."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        sdk_client: Any | None = None,
    ) -> None:
        self.config = config or load_config()
        self._sdk_client = sdk_client

    def _validate_configuration(self) -> tuple[str, str]:
        if not self.config.has_gemini_api_key:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and set "
                "a valid GEMINI_API_KEY in your environment."
            )
        if not self.config.has_gemini_model:
            raise GeminiConfigurationError(
                "GEMINI_MODEL is not configured. Set GEMINI_MODEL in .env or environment "
                "to an API-accessible Gemini model identifier."
            )
        return self.config.gemini_api_key, self.config.gemini_model

    def _get_client(self, api_key: str) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client
        timeout_ms = max(1000, int(self.config.gemini_timeout_seconds * 1000))
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def assess_image(
        self,
        image_path: Path | str,
        *,
        quality: ImageQualityAssessment | None = None,
    ) -> GeminiAssessmentPayload:
        """Send an image to Gemini and return a Pydantic-validated damage payload."""
        api_key, model_id = self._validate_configuration()

        src = Path(image_path)
        if not src.exists() or not src.is_file():
            raise GeminiValidationError(f"Image file does not exist or is unreadable: {src}")

        raw_bytes = src.read_bytes()
        if not raw_bytes:
            raise GeminiValidationError(f"Image file is empty (0 bytes): {src}")
        mime_type = _detect_mime_type(raw_bytes)

        prompt_text = build_assessment_prompt(quality)
        image_part = types.Part.from_bytes(data=raw_bytes, mime_type=mime_type)
        gen_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.1,
            response_mime_type="application/json",
            response_json_schema=GeminiAssessmentPayload.model_json_schema(),
        )

        client = self._get_client(api_key)
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=[image_part, prompt_text],
                config=gen_config,
            )
        except TimeoutError as exc:
            raise GeminiTimeoutError(
                f"Gemini request timed out after {self.config.gemini_timeout_seconds}s."
            ) from exc
        except genai_errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            safe_msg = _sanitize_error_message(str(exc), api_key)
            if status_code in {401, 403}:
                raise GeminiAuthError(
                    f"Gemini authentication/authorization failed (HTTP {status_code}): {safe_msg}"
                ) from exc
            if status_code == 429:
                raise GeminiRateLimitError(
                    f"Gemini rate limit exceeded (HTTP 429): {safe_msg}"
                ) from exc
            if status_code in {408, 504}:
                raise GeminiTimeoutError(
                    f"Gemini request timed out (HTTP {status_code}): {safe_msg}"
                ) from exc
            raise GeminiAPIError(
                f"Gemini API error (status={status_code}): {safe_msg}"
            ) from exc
        except Exception as exc:
            # Handle transport/client timeouts or unexpected SDK exceptions safely
            msg = _sanitize_error_message(str(exc), api_key)
            if "timed out" in msg.lower() or "timeout" in msg.lower():
                raise GeminiTimeoutError(f"Gemini request timed out: {msg}") from exc
            raise GeminiAPIError(f"Gemini request failed: {msg}") from exc

        raw_text = _extract_response_text(response)
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise GeminiValidationError(
                f"Gemini returned invalid JSON: {exc.msg}"
            ) from exc

        if not isinstance(parsed, dict):
            raise GeminiValidationError(
                "Gemini JSON response must be an object matching GeminiAssessmentPayload."
            )

        try:
            return GeminiAssessmentPayload.model_validate(parsed)
        except ValidationError as exc:
            raise GeminiValidationError(
                f"Gemini output failed Pydantic validation: {exc}"
            ) from exc
