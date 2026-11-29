"""Gemini API multimodal client with strict Pydantic validation, retries, and error handling."""

from __future__ import annotations

import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image, JpegImagePlugin, UnidentifiedImageError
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


class GeminiUnsupportedModelError(GeminiClientError):
    """Raised when the configured GEMINI_MODEL ID is not found or unsupported by the API."""


class GeminiRateLimitError(GeminiClientError):
    """Raised when the Gemini API returns HTTP 429 rate limiting."""


class GeminiTimeoutError(GeminiClientError):
    """Raised when a Gemini request times out."""


class GeminiAPIError(GeminiClientError):
    """Raised on general Gemini transport or server errors."""


class GeminiValidationError(GeminiClientError):
    """Raised when Gemini returns empty, malformed JSON, or schema-invalid output."""


class GeminiConnectivityStatus(BaseModel):
    """Outcome of a safe Gemini API credentials & model availability check."""

    model_config = ConfigDict(extra="forbid")

    connected: bool
    model_id: str
    detail: str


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
            # Treat JPEG-backed MPO containers (common in DJI UAV cameras) as standard image/jpeg.
            if fmt == "MPO" and isinstance(img, JpegImagePlugin.JpegImageFile):
                fmt = "JPEG"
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


def _classify_api_error(
    exc: genai_errors.APIError,
    *,
    api_key: str,
    model_id: str,
) -> tuple[GeminiClientError, bool]:
    """Map an APIError to a typed exception and indicate whether it is transient/retryable."""
    status_code = getattr(exc, "code", None)
    safe_msg = _sanitize_error_message(str(exc), api_key)
    lowered = safe_msg.lower()

    if status_code in {401, 403}:
        return (
            GeminiAuthError(
                f"Gemini authentication/authorization failed (HTTP {status_code}): {safe_msg}"
            ),
            False,
        )
    if status_code == 404 or (
        status_code == 400
        and any(
            hint in lowered
            for hint in ("not found", "unsupported", "invalid model", "unknown model")
        )
    ):
        return (
            GeminiUnsupportedModelError(
                f"Configured GEMINI_MODEL '{model_id}' is unavailable or unsupported (HTTP {status_code}): {safe_msg}"
            ),
            False,
        )
    if status_code == 429:
        return (
            GeminiRateLimitError(
                f"Gemini rate limit exceeded (HTTP 429): {safe_msg}"
            ),
            True,
        )
    if status_code in {408, 504}:
        return (
            GeminiTimeoutError(
                f"Gemini request timed out (HTTP {status_code}): {safe_msg}"
            ),
            True,
        )
    if isinstance(status_code, int) and status_code >= 500:
        return (
            GeminiAPIError(f"Gemini server error (HTTP {status_code}): {safe_msg}"),
            True,
        )
    return (
        GeminiAPIError(f"Gemini API error (status={status_code}): {safe_msg}"),
        False,
    )


class GeminiClient:
    """Modular Gemini API client using `google-genai` with bounded retries and validation."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        sdk_client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or load_config()
        self._sdk_client = sdk_client
        self._sleep_fn = sleep_fn

    def _validate_configuration(self) -> tuple[str, str]:
        if not self.config.has_gemini_api_key:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and set "
                "a valid GEMINI_API_KEY in your environment."
            )
        if not self.config.has_gemini_model:
            raise GeminiConfigurationError(
                "GEMINI_MODEL is not configured. Set GEMINI_MODEL in .env or environment "
                "to a verified API-accessible Gemini model identifier."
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

    def check_connectivity(self) -> GeminiConnectivityStatus:
        """Verify Gemini credentials and configured model access without exposing secrets."""
        api_key, model_id = self._validate_configuration()
        client = self._get_client(api_key)
        try:
            info = client.models.get(model=model_id)
        except genai_errors.APIError as exc:
            mapped, _ = _classify_api_error(exc, api_key=api_key, model_id=model_id)
            raise mapped from exc
        except TimeoutError as exc:
            raise GeminiTimeoutError(
                f"Gemini connectivity check timed out after {self.config.gemini_timeout_seconds}s."
            ) from exc
        except Exception as exc:
            safe_msg = _sanitize_error_message(str(exc), api_key)
            raise GeminiAPIError(f"Gemini connectivity check failed: {safe_msg}") from exc

        resolved_name = getattr(info, "name", None) or model_id
        return GeminiConnectivityStatus(
            connected=True,
            model_id=model_id,
            detail=f"Verified Gemini API access for model '{resolved_name}'.",
        )

    def assess_image(
        self,
        image_path: Path | str,
        *,
        quality: ImageQualityAssessment | None = None,
    ) -> GeminiAssessmentPayload:
        """Send an image to Gemini with bounded transient retries and Pydantic validation."""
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
        max_attempts = 1 + self.config.gemini_max_retries
        response: Any = None

        for attempt in range(max_attempts):
            try:
                response = client.models.generate_content(
                    model=model_id,
                    contents=[image_part, prompt_text],
                    config=gen_config,
                )
                break
            except TimeoutError as exc:
                mapped: GeminiClientError = GeminiTimeoutError(
                    f"Gemini request timed out after {self.config.gemini_timeout_seconds}s."
                )
                retryable = True
                cause: BaseException = exc
            except genai_errors.APIError as exc:
                mapped, retryable = _classify_api_error(
                    exc, api_key=api_key, model_id=model_id
                )
                cause = exc
            except (ConnectionError, OSError) as exc:
                msg = _sanitize_error_message(str(exc), api_key)
                if "timed out" in msg.lower() or "timeout" in msg.lower():
                    mapped = GeminiTimeoutError(f"Gemini request timed out: {msg}")
                else:
                    mapped = GeminiAPIError(f"Gemini network error: {msg}")
                retryable = True
                cause = exc
            except Exception as exc:
                msg = _sanitize_error_message(str(exc), api_key)
                if "timed out" in msg.lower() or "timeout" in msg.lower():
                    mapped = GeminiTimeoutError(f"Gemini request timed out: {msg}")
                    retryable = True
                else:
                    mapped = GeminiAPIError(f"Gemini request failed: {msg}")
                    retryable = False
                cause = exc

            if not retryable or attempt >= max_attempts - 1:
                raise mapped from cause

            delay = self.config.gemini_retry_backoff_seconds * (2**attempt)
            if delay > 0:
                self._sleep_fn(delay)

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
