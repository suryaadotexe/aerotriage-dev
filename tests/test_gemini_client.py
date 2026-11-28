"""Mocked unit tests for GeminiClient configuration, structured output, and error handling."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors
from PIL import Image

from ai.gemini_client import (
    GeminiAPIError,
    GeminiAuthError,
    GeminiClient,
    GeminiConfigurationError,
    GeminiRateLimitError,
    GeminiTimeoutError,
    GeminiValidationError,
)
from config import load_config
from schemas import DamageSeverityLevel


def _create_test_png(path: Path) -> Path:
    buf = BytesIO()
    Image.new("RGB", (600, 600), color=(90, 120, 110)).save(buf, format="PNG")
    path.write_bytes(buf.getvalue())
    return path


def _valid_payload_dict(
    *,
    bldg_observed: bool = True,
    bldg_status: str = "observed",
    bldg_severity: str = "major",
    road_observed: bool = True,
    road_status: str = "observed",
    road_severity: str = "moderate",
    road_blocked: bool = True,
) -> dict:
    return {
        "building_damage": {
            "observed": bldg_observed,
            "observation_status": bldg_status,
            "severity": bldg_severity,
            "confidence": 0.85,
            "affected_count_estimate": 3 if bldg_observed else 0,
            "indicators": ["missing_roof_sheeting"] if bldg_observed else [],
            "explanation": "Roof sheeting torn off." if bldg_observed else "Roofs appear intact.",
            "uncertainty_notes": "",
        },
        "road_damage": {
            "observed": road_observed,
            "observation_status": road_status,
            "severity": road_severity,
            "confidence": 0.78,
            "blocked_or_impassable": road_blocked,
            "indicators": ["fallen_tree_on_road"] if road_observed else [],
            "explanation": "Roadway blocked by tree debris." if road_observed else "Road clear.",
            "uncertainty_notes": "",
        },
        "overall_limitations": "Oblique aerial angle; shaded alleys partially obscured.",
        "human_review_recommended": False,
    }


class _FakeModels:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(kwargs)


class _FakeSDKClient:
    def __init__(self, handler) -> None:
        self.models = _FakeModels(handler)


def _configured(tmp_path: Path, *, api_key: str = "dummy-test-key", model: str = "configured-test-model"):
    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path)
    return cfg.model_copy(update={"gemini_api_key": api_key, "gemini_model": model})


def test_successful_structured_responses_and_model_config(tmp_path: Path) -> None:
    img = _create_test_png(tmp_path / "sample.png")
    cfg = _configured(tmp_path, model="gemini-custom-test-id")

    # 1. Both building and road damage
    sdk = _FakeSDKClient(lambda _kw: SimpleNamespace(text=json.dumps(_valid_payload_dict())))
    client = GeminiClient(cfg, sdk_client=sdk)
    res = client.assess_image(img)

    assert sdk.models.calls[0]["model"] == "gemini-custom-test-id"
    assert res.building_damage.observed is True
    assert res.building_damage.severity == DamageSeverityLevel.MAJOR
    assert res.building_damage.confidence_is_calibrated is False
    assert res.road_damage.observed is True
    assert res.road_damage.blocked_or_impassable is True

    # 2. No observed building damage, road damage present
    no_bldg = _valid_payload_dict(
        bldg_observed=False,
        bldg_status="not_observed",
        bldg_severity="none",
        road_observed=True,
        road_status="observed",
        road_severity="major",
        road_blocked=True,
    )
    client2 = GeminiClient(
        cfg,
        sdk_client=_FakeSDKClient(lambda _kw: SimpleNamespace(text=json.dumps(no_bldg))),
    )
    res2 = client2.assess_image(img)
    assert res2.building_damage.observed is False
    assert res2.building_damage.observation_status == "not_observed"
    assert res2.building_damage.severity == DamageSeverityLevel.NONE
    assert res2.road_damage.observed is True
    assert res2.road_damage.severity == DamageSeverityLevel.MAJOR


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "   ",
        "{not-valid-json",
        json.dumps({"building_damage": {"observed": True}}),  # missing required fields
        json.dumps(
            {
                **_valid_payload_dict(),
                "building_damage": {
                    **_valid_payload_dict()["building_damage"],
                    "severity": "catastrophic_invalid",
                },
            }
        ),
        json.dumps(
            {
                **_valid_payload_dict(),
                "road_damage": {
                    **_valid_payload_dict()["road_damage"],
                    "confidence": 1.45,
                },
            }
        ),
        json.dumps(
            {
                **_valid_payload_dict(),
                "flood_damage": {"observed": True},  # out-of-scope MVP violation
            }
        ),
    ],
)
def test_invalid_or_empty_outputs_raise_validation_error(tmp_path: Path, bad_text: str) -> None:
    img = _create_test_png(tmp_path / "sample.png")
    cfg = _configured(tmp_path)
    client = GeminiClient(
        cfg,
        sdk_client=_FakeSDKClient(lambda _kw: SimpleNamespace(text=bad_text)),
    )
    with pytest.raises(GeminiValidationError):
        client.assess_image(img)


def test_none_response_raises_validation_error(tmp_path: Path) -> None:
    img = _create_test_png(tmp_path / "sample.png")
    cfg = _configured(tmp_path)
    client = GeminiClient(cfg, sdk_client=_FakeSDKClient(lambda _kw: None))
    with pytest.raises(GeminiValidationError, match="empty"):
        client.assess_image(img)


def test_missing_api_key_and_model_raise_configuration_error(tmp_path: Path) -> None:
    img = _create_test_png(tmp_path / "sample.png")

    no_key_cfg = _configured(tmp_path, api_key="", model="some-model")
    with pytest.raises(GeminiConfigurationError, match="GEMINI_API_KEY"):
        GeminiClient(no_key_cfg).assess_image(img)

    no_model_cfg = _configured(tmp_path, api_key="dummy-key", model="")
    with pytest.raises(GeminiConfigurationError, match="GEMINI_MODEL"):
        GeminiClient(no_model_cfg).assess_image(img)


def test_timeout_auth_rate_limit_and_api_errors_handled_and_sanitized(tmp_path: Path) -> None:
    img = _create_test_png(tmp_path / "sample.png")
    secret_marker = "SECRET-UNIT-TEST-KEY-999"
    cfg = _configured(tmp_path, api_key=secret_marker)

    # Timeout
    def _raise_timeout(_kw):
        raise TimeoutError("request timed out")

    with pytest.raises(GeminiTimeoutError):
        GeminiClient(cfg, sdk_client=_FakeSDKClient(_raise_timeout)).assess_image(img)

    # Auth failure (401) must redact API key
    def _raise_auth(_kw):
        raise genai_errors.ClientError(
            401, {"error": {"message": f"Invalid key {secret_marker}"}}
        )

    with pytest.raises(GeminiAuthError) as exc_info:
        GeminiClient(cfg, sdk_client=_FakeSDKClient(_raise_auth)).assess_image(img)
    assert secret_marker not in str(exc_info.value)

    # Rate limit (429)
    def _raise_rate(_kw):
        raise genai_errors.ClientError(429, {"error": {"message": "Quota exceeded"}})

    with pytest.raises(GeminiRateLimitError):
        GeminiClient(cfg, sdk_client=_FakeSDKClient(_raise_rate)).assess_image(img)

    # Server error (500)
    def _raise_server(_kw):
        raise genai_errors.ServerError(500, {"error": {"message": "Internal error"}})

    with pytest.raises(GeminiAPIError):
        GeminiClient(cfg, sdk_client=_FakeSDKClient(_raise_server)).assess_image(img)
