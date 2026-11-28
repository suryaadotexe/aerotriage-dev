"""Mocked unit tests for optional, capability-verified Roboflow detection client."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image

from ai.roboflow_client import RoboflowClient
from config import load_config
from schemas import DamageDomain


def _create_test_png(path: Path) -> Path:
    buf = BytesIO()
    Image.new("RGB", (600, 600), color=(90, 120, 110)).save(buf, format="PNG")
    path.write_bytes(buf.getvalue())
    return path


class _FakeRoboflowSDK:
    def __init__(self, payload=None, exc: Exception | None = None) -> None:
        self._payload = payload
        self._exc = exc
        self.calls: list[tuple[str, str]] = []

    def infer(self, image_path: str, model_id: str):
        self.calls.append((image_path, model_id))
        if self._exc is not None:
            raise self._exc
        return self._payload


def test_missing_credentials_or_unverified_classes_disable_roboflow_safely(
    tmp_path: Path,
) -> None:
    img = _create_test_png(tmp_path / "sample.png")
    base_cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path)

    # 1. Missing API key
    no_key = base_cfg.model_copy(
        update={
            "roboflow_api_key": "",
            "roboflow_model_id": "ws/model/1",
            "roboflow_verified_class_map": {"damaged_roof": "building"},
        }
    )
    res_no_key = RoboflowClient(no_key).detect_damage(img)
    assert res_no_key.status == "disabled"
    assert res_no_key.detections == []

    # 2. Missing model ID
    no_model = base_cfg.model_copy(
        update={
            "roboflow_api_key": "dummy-rf-key",
            "roboflow_model_id": "",
            "roboflow_verified_class_map": {"damaged_roof": "building"},
        }
    )
    res_no_model = RoboflowClient(no_model).detect_damage(img)
    assert res_no_model.status == "disabled"

    # 3. Credentials present but model classes NOT verified
    unverified = base_cfg.model_copy(
        update={
            "roboflow_api_key": "dummy-rf-key",
            "roboflow_model_id": "ws/generic-buildings/1",
            "roboflow_verified_class_map": {},
        }
    )
    assert unverified.is_roboflow_enabled is False
    res_unverified = RoboflowClient(unverified).detect_damage(img)
    assert res_unverified.status == "disabled"
    assert "not been verified" in res_unverified.reason


def test_valid_detections_unsupported_classes_and_invalid_boxes(tmp_path: Path) -> None:
    img = _create_test_png(tmp_path / "sample.png")
    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path).model_copy(
        update={
            "roboflow_api_key": "dummy-rf-key",
            "roboflow_model_id": "odisha/damage-v1/2",
            "roboflow_verified_class_map": {
                "damaged_roof": "building",
                "road_debris": "road",
            },
        }
    )
    fake_payload = {
        "predictions": [
            # Valid building box
            {
                "class": "damaged_roof",
                "confidence": 0.87,
                "x": 200.0,
                "y": 200.0,
                "width": 100.0,
                "height": 80.0,
            },
            # Valid road box
            {
                "class": "road_debris",
                "confidence": 0.74,
                "x": 350.0,
                "y": 400.0,
                "width": 120.0,
                "height": 60.0,
            },
            # Unsupported class -> ignored, never forced into building/road
            {
                "class": "flood_water",
                "confidence": 0.92,
                "x": 100.0,
                "y": 100.0,
                "width": 50.0,
                "height": 50.0,
            },
            # Invalid box (negative origin after x - w/2) -> rejected
            {
                "class": "damaged_roof",
                "confidence": 0.80,
                "x": 10.0,
                "y": 10.0,
                "width": 100.0,
                "height": 100.0,
            },
            # Invalid confidence (> 1.0) -> rejected
            {
                "class": "road_debris",
                "confidence": 1.3,
                "x": 200.0,
                "y": 200.0,
                "width": 40.0,
                "height": 40.0,
            },
        ]
    }

    sdk = _FakeRoboflowSDK(payload=fake_payload)
    result = RoboflowClient(cfg, sdk_client=sdk).detect_damage(img)

    assert result.status == "completed"
    assert len(result.detections) == 2
    assert result.detections[0].domain == DamageDomain.BUILDING
    assert result.detections[0].label == "damaged_roof"
    assert result.detections[0].provider == "roboflow"
    assert result.detections[0].x_min == 150.0
    assert result.detections[0].x_max == 250.0
    assert result.detections[1].domain == DamageDomain.ROAD
    assert result.ignored_labels == ["flood_water"]
    assert len(result.validation_errors) == 2


def test_roboflow_api_failure_returns_failed_result_safely(tmp_path: Path) -> None:
    img = _create_test_png(tmp_path / "sample.png")
    secret_key = "RF-SECRET-KEY-12345"
    cfg = load_config(env_file=tmp_path / "missing.env", base_dir=tmp_path).model_copy(
        update={
            "roboflow_api_key": secret_key,
            "roboflow_model_id": "odisha/damage/1",
            "roboflow_verified_class_map": {"damaged_roof": "building"},
        }
    )
    sdk = _FakeRoboflowSDK(exc=RuntimeError(f"Connection failed for {secret_key}"))
    result = RoboflowClient(cfg, sdk_client=sdk).detect_damage(img)

    assert result.status == "failed"
    assert result.detections == []
    assert result.error_message is not None
    assert secret_key not in result.error_message
