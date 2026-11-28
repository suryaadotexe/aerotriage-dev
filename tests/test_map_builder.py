"""Unit tests for Folium Odisha map builder, severity legend, layers, and heatmap guards."""

from __future__ import annotations

from pathlib import Path

from config import MapConfig
from data.sample_odisha import seed_simulated_sample_data
from db.database import init_database
from mapping.heatmap import evaluate_aggregation_eligibility
from mapping.map_builder import build_odisha_map, render_map_html
from mapping.map_data import LocationMapPoint, PreparedMapDataset, prepare_map_dataset
from mapping.markers import build_marker_popup_html, get_severity_color
from mapping.street_view import build_street_view_link
from schemas import DataOrigin, GeoCoordinate, ReliefPriorityTier


def _make_point(
    code: str,
    *,
    lat: float | None = 19.81,
    lon: float | None = 85.83,
    origin: DataOrigin = DataOrigin.UPLOADED,
    combined: float | None = 60.0,
    building: float | None = 70.0,
    road: float | None = 50.0,
    priority: float | None = 65.0,
    tier: ReliefPriorityTier = ReliefPriorityTier.HIGH,
) -> LocationMapPoint:
    valid = lat is not None and lon is not None
    coords = (
        GeoCoordinate(
            latitude=lat,
            longitude=lon,
            source="simulated_sample" if origin == DataOrigin.SIMULATED else "user_supplied",
        )
        if valid
        else None
    )
    return LocationMapPoint(
        location_code=code,
        area_name=f"Area {code}",
        district="Puri",
        origin=origin,
        coordinate_valid=valid,
        latitude=lat,
        longitude=lon,
        coordinate_source=coords.source if coords else None,
        building_severity_score=building,
        road_severity_score=road,
        combined_damage_severity=combined,
        priority_score=priority,
        priority_tier=tier,
        analysable_image_count=2 if combined is not None else 0,
        uncertain_image_count=0,
        unusable_image_count=0,
        total_media_count=2,
        human_review_status="verified" if combined is not None else "no_assessments",
        street_view=build_street_view_link(coords, origin=origin),
    )


def test_severity_color_scale_and_missing_value_handling() -> None:
    assert get_severity_color(None)[0] == "#6B7280"
    assert "Not available" in get_severity_color(None)[1]
    assert get_severity_color(10.0)[0] == "#16A34A"
    assert get_severity_color(35.0)[0] == "#EAB308"
    assert get_severity_color(60.0)[0] == "#EA580C"
    assert get_severity_color(85.0)[0] == "#DC2626"

    # Missing values in popup must display Not available / Insufficient evidence, not zero
    missing_pt = _make_point(
        "ODI-MISS",
        combined=None,
        building=None,
        road=None,
        priority=None,
        tier=ReliefPriorityTier.INSUFFICIENT_DATA,
    )
    popup_html = build_marker_popup_html(missing_pt)
    assert "Not available (Insufficient evidence)" in popup_html
    assert "0.0/100" not in popup_html


def test_empty_dataset_uses_odisha_default_extent_with_no_markers() -> None:
    empty_ds = PreparedMapDataset()
    cfg = MapConfig()
    res = build_odisha_map(empty_ds, map_config=cfg)
    rendered = render_map_html(res)

    assert res.folium_map.location == [cfg.default_center_lat, cfg.default_center_lon]
    assert res.layers_created == []
    assert res.aggregation.eligible is False
    assert "AeroTriage Odisha — Damage Severity" in rendered
    assert "CircleMarker" not in rendered


def test_map_creation_layer_controls_and_simulated_warning(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "map_render.db")
    seed_simulated_sample_data(db_file)
    dataset = prepare_map_dataset(db_path=db_file)

    res = build_odisha_map(dataset)
    rendered = render_map_html(res)

    assert "Simulated Sample Locations (Demo Only)" in res.layers_created
    assert "Building Damage Severity" in res.layers_created
    assert "Road Damage Severity" in res.layers_created
    assert "Relief Priority Markers (Prototype Heuristic)" in res.layers_created
    # Only 3 plotted simulated locations < 5 min_points_for_heatmap -> no misleading heatmap
    assert res.aggregation.eligible is False
    assert "Severity Density Zone" not in " ".join(res.layers_created)
    assert "SIMULATED LOCATIONS SHOWN" in rendered
    assert "L.control.layers(" in rendered
    assert "OpenStreetMap" in rendered


def test_heatmap_safeguard_enforces_minimum_points_and_excludes_missing_coords() -> None:
    # 4 valid scored + 2 excluded (missing coords) -> still < 5 -> NOT eligible
    pts_4 = [_make_point(f"U-{i}", lat=19.8 + i * 0.1, lon=85.8 + i * 0.1) for i in range(4)]
    elig_4 = evaluate_aggregation_eligibility(pts_4, min_points=5)
    assert elig_4.eligible is False
    assert elig_4.point_count == 4

    # 5 valid scored simulated points -> eligible and explicitly labelled simulated
    pts_5 = [
        _make_point(
            f"S-{i}",
            lat=19.8 + i * 0.1,
            lon=85.8 + i * 0.1,
            origin=DataOrigin.SIMULATED,
        )
        for i in range(5)
    ]
    elig_5 = evaluate_aggregation_eligibility(pts_5, min_points=5)
    assert elig_5.eligible is True
    assert elig_5.contains_simulated is True

    ds = PreparedMapDataset(
        plotted_points=pts_5,
        excluded_locations=[_make_point("NO-COORD", lat=None, lon=None)],
        contains_simulated_data=True,
        plotted_simulated_count=5,
    )
    built = build_odisha_map(ds)
    assert "Severity Density Zone [SIMULATED DATA]" in built.layers_created
    html_out = render_map_html(built)
    assert "Severity Density Zone [SIMULATED DATA]" in html_out


def test_custom_tile_config_and_popup_xss_escaping() -> None:
    pt = _make_point("ODI-<script>alert(1)</script>")
    pt = pt.model_copy(update={"area_name": "Ward <img src=x onerror=alert(1)>"})
    ds = PreparedMapDataset(
        plotted_points=[pt],
        plotted_uploaded_count=1,
    )
    custom_cfg = MapConfig(
        tile_url="http://localhost:8080/tiles/{z}/{x}/{y}.png",
        tile_attribution="Local Hackathon Tile Server",
    )
    built = build_odisha_map(ds, map_config=custom_cfg)
    html_out = render_map_html(built)

    assert "custom:http://localhost:8080/tiles/{z}/{x}/{y}.png" == built.tile_mode
    assert "Local Hackathon Tile Server" in html_out
    assert "<script>alert(1)</script>" not in html_out
    assert "<img src=x onerror=alert(1)>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in build_marker_popup_html(pt)
