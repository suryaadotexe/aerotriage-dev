"""Unit tests for the external street-level map-view URL helper."""

from __future__ import annotations

import math

from mapping.street_view import build_street_view_link
from schemas import DataOrigin, GeoCoordinate


def test_valid_uploaded_coordinate_generates_external_street_view_link() -> None:
    coords = GeoCoordinate(latitude=19.8135, longitude=85.8312, source="user_supplied")
    res = build_street_view_link(coords, origin=DataOrigin.UPLOADED)

    assert res.available is True
    assert res.is_external_action is True
    assert res.is_simulated_coordinate is False
    assert res.url == "https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=19.813500,85.831200"
    assert "external map-view link" in res.disclaimer.lower()
    assert "not guaranteed" in res.disclaimer.lower()


def test_missing_and_invalid_coordinates_return_unavailable() -> None:
    missing = build_street_view_link(None, origin=DataOrigin.UPLOADED)
    assert missing.available is False
    assert missing.url is None
    assert missing.unavailable_reason is not None

    # Construct unvalidated GeoCoordinate-like invalid value via model_construct to test guard
    out_of_range = GeoCoordinate.model_construct(
        latitude=95.0, longitude=85.83, source="user_supplied"
    )
    bad = build_street_view_link(out_of_range)
    assert bad.available is False
    assert bad.url is None
    assert "out of valid range" in (bad.unavailable_reason or "")

    nan_coord = GeoCoordinate.model_construct(
        latitude=math.nan, longitude=85.83, source="user_supplied"
    )
    bad_nan = build_street_view_link(nan_coord)
    assert bad_nan.available is False
    assert bad_nan.url is None


def test_simulated_coordinates_clearly_labelled_in_street_view_result() -> None:
    sim_coords = GeoCoordinate(
        latitude=20.5010, longitude=86.4220, source="simulated_sample"
    )
    res = build_street_view_link(sim_coords, origin=DataOrigin.SIMULATED)

    assert res.available is True
    assert res.is_simulated_coordinate is True
    assert "SIMULATED SAMPLE COORDINATE WARNING" in res.disclaimer
