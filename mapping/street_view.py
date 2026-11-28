"""External street-level map-view URL helper for AeroTriage Odisha.

Aerial imagery and street-level imagery are distinct sources. This module only
constructs a safe external destination link from validated coordinates without
scraping, downloading imagery, or claiming street-level coverage exists.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict

from config import MapConfig
from schemas import DataOrigin, GeoCoordinate


class StreetViewLinkResult(BaseModel):
    """Result of generating an external street-level map destination."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    url: str | None = None
    provider: str = "Google Maps Street View (External Link)"
    is_external_action: bool = True
    is_simulated_coordinate: bool = False
    disclaimer: str
    unavailable_reason: str | None = None


def is_valid_lat_lon(latitude: float | None, longitude: float | None) -> bool:
    """Return True when latitude and longitude are finite and within WGS84 bounds."""
    if latitude is None or longitude is None:
        return False
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        return False
    return (-90.0 <= latitude <= 90.0) and (-180.0 <= longitude <= 180.0)


def build_street_view_link(
    coordinates: GeoCoordinate | None,
    *,
    origin: DataOrigin = DataOrigin.UPLOADED,
    map_config: MapConfig | None = None,
) -> StreetViewLinkResult:
    """Build a safe external street-level view URL from validated coordinates."""
    cfg = map_config or MapConfig()
    is_simulated = origin == DataOrigin.SIMULATED or (
        coordinates is not None and coordinates.source == "simulated_sample"
    )

    if coordinates is None:
        return StreetViewLinkResult(
            available=False,
            url=None,
            is_simulated_coordinate=is_simulated,
            disclaimer="No street-level link generated; coordinates are missing and never inferred.",
            unavailable_reason="Coordinates are missing for this location.",
        )

    lat = coordinates.latitude
    lon = coordinates.longitude
    if not is_valid_lat_lon(lat, lon):
        return StreetViewLinkResult(
            available=False,
            url=None,
            is_simulated_coordinate=is_simulated,
            disclaimer="Invalid geographic coordinates rejected; street-level link withheld.",
            unavailable_reason=(
                f"Coordinates out of valid range: latitude={lat}, longitude={lon}."
            ),
        )

    url = f"{cfg.street_view_base_url}{lat:.6f},{lon:.6f}"
    sim_prefix = (
        "SIMULATED SAMPLE COORDINATE WARNING: These coordinates are simulated demonstration values, not a real disaster site. "
        if is_simulated
        else ""
    )
    disclaimer = (
        f"{sim_prefix}External map-view link only (not embedded aerial imagery). "
        "Street-level coverage is not guaranteed at every location; the external "
        "provider determines whether nearby imagery is available."
    )

    return StreetViewLinkResult(
        available=True,
        url=url,
        is_simulated_coordinate=is_simulated,
        disclaimer=disclaimer,
        unavailable_reason=None,
    )
