"""Odisha Folium map builder with independent layers, legend, and offline resilience."""

from __future__ import annotations

import html
from dataclasses import dataclass

import folium

from config import MapConfig
from mapping.heatmap import AggregationEligibility, add_severity_heatmap_layer
from mapping.map_data import LocationMapPoint, PreparedMapDataset
from mapping.markers import (
    SEVERITY_LEGEND,
    build_marker_popup_html,
    build_marker_tooltip,
    format_score_value,
    get_priority_color,
    get_severity_color,
)
from schemas import DataOrigin


@dataclass
class MapBuildResult:
    """Container returned by `build_odisha_map` for rendering and inspection."""

    folium_map: folium.Map
    dataset: PreparedMapDataset
    aggregation: AggregationEligibility
    layers_created: list[str]
    tile_mode: str
    warnings: list[str]


def _add_circle_marker(
    group: folium.FeatureGroup,
    point: LocationMapPoint,
    *,
    color: str,
    focus_label: str,
    focus_value: str,
    radius: int = 9,
) -> None:
    assert point.latitude is not None and point.longitude is not None
    is_sim = point.origin == DataOrigin.SIMULATED
    folium.CircleMarker(
        location=[point.latitude, point.longitude],
        radius=radius,
        color="#111827" if not is_sim else "#B45309",
        weight=2,
        dash_array="4,4" if is_sim else None,
        fill=True,
        fill_color=color,
        fill_opacity=0.85,
        tooltip=build_marker_tooltip(
            point, focus_label=focus_label, focus_value=focus_value
        ),
        popup=folium.Popup(build_marker_popup_html(point), max_width=340),
    ).add_to(group)


def _build_legend_overlay_html(
    dataset: PreparedMapDataset,
    aggregation: AggregationEligibility,
) -> str:
    legend_rows = "".join(
        (
            "<div style='display:flex;align-items:center;gap:6px;margin:2px 0;'>"
            f"<span style='display:inline-block;width:11px;height:11px;border-radius:50%;"
            f"background:{band.color_hex};border:1px solid #374151;'></span>"
            f"<span>{html.escape(band.label)}</span></div>"
        )
        for band in SEVERITY_LEGEND
    )

    sim_banner = ""
    if dataset.contains_simulated_data:
        sim_banner = (
            "<div style='background:#FEF3C7;color:#92400E;padding:4px 6px;"
            "border-left:3px solid #D97706;margin-top:6px;font-weight:600;'>"
            "SIMULATED LOCATIONS SHOWN — NOT REAL DISASTER INCIDENTS</div>"
        )

    excluded_note = ""
    if dataset.excluded_locations:
        excluded_note = (
            "<div style='color:#4B5563;margin-top:4px;'>"
            f"{len(dataset.excluded_locations)} location(s) omitted from map "
            "(missing/invalid coordinates); see non-map list.</div>"
        )

    return (
        "<div style='position:fixed;bottom:18px;left:18px;z-index:9999;"
        "background:rgba(255,255,255,0.95);padding:10px 12px;border-radius:6px;"
        "border:1px solid #D1D5DB;font-family:sans-serif;font-size:11px;"
        "max-width:270px;box-shadow:0 2px 6px rgba(0,0,0,0.15);'>"
        "<div style='font-weight:700;margin-bottom:4px;'>"
        "AeroTriage Odisha — Damage Severity</div>"
        f"{legend_rows}"
        "<div style='border-top:1px solid #E5E7EB;margin-top:5px;padding-top:4px;color:#374151;'>"
        "Relief priority is shown as a separate layer (unvalidated prototype heuristic).</div>"
        f"<div style='color:#4B5563;margin-top:3px;'>{html.escape(aggregation.reason)}</div>"
        f"{sim_banner}{excluded_note}"
        "</div>"
    )


def build_odisha_map(
    dataset: PreparedMapDataset,
    *,
    map_config: MapConfig | None = None,
    include_heatmap: bool = True,
) -> MapBuildResult:
    """Build an Odisha-focused Folium map with independent, provenance-aware layers."""
    cfg = map_config or MapConfig()
    warnings = list(dataset.data_warnings)

    folium_map = folium.Map(
        location=[cfg.default_center_lat, cfg.default_center_lon],
        zoom_start=cfg.default_zoom,
        tiles=None,
        control_scale=True,
    )

    if cfg.tile_url:
        folium.TileLayer(
            tiles=cfg.tile_url,
            attr=cfg.tile_attribution,
            name="Configured Map Tiles",
        ).add_to(folium_map)
        tile_mode = f"custom:{cfg.tile_url}"
    else:
        folium.TileLayer(
            tiles=cfg.tile_name,
            attr=cfg.tile_attribution,
            name=cfg.tile_name,
        ).add_to(folium_map)
        tile_mode = cfg.tile_name

    if cfg.offline_fallback_enabled:
        folium_map.get_root().header.add_child(
            folium.Element(
                "<style>.leaflet-container{background:#E5E7EB;}</style>"
            )
        )

    layers_created: list[str] = []
    plotted = dataset.plotted_points
    uploaded_points = [p for p in plotted if p.origin == DataOrigin.UPLOADED]
    simulated_points = [p for p in plotted if p.origin == DataOrigin.SIMULATED]

    # 1. Assessed Locations (Combined Severity) — primary default layer when uploaded or plotted exist
    if uploaded_points:
        layer_name = "Assessed Locations (Combined Severity)"
        group = folium.FeatureGroup(name=layer_name, show=True)
        for pt in uploaded_points:
            color, _ = get_severity_color(pt.combined_damage_severity)
            _add_circle_marker(
                group,
                pt,
                color=color,
                focus_label="Combined Severity",
                focus_value=format_score_value(pt.combined_damage_severity),
            )
        group.add_to(folium_map)
        layers_created.append(layer_name)

    # 2. Simulated Sample Locations (explicitly separated and labelled)
    if simulated_points:
        sim_layer_name = "Simulated Sample Locations (Demo Only)"
        sim_group = folium.FeatureGroup(name=sim_layer_name, show=True)
        for pt in simulated_points:
            color, _ = get_severity_color(pt.combined_damage_severity)
            _add_circle_marker(
                sim_group,
                pt,
                color=color,
                focus_label="Combined Severity [SIMULATED]",
                focus_value=format_score_value(pt.combined_damage_severity),
            )
        sim_group.add_to(folium_map)
        layers_created.append(sim_layer_name)

    # 3. Building Damage Severity layer (only if >= 1 plotted point has building score)
    bldg_points = [p for p in plotted if p.building_severity_score is not None]
    if bldg_points:
        bldg_layer_name = "Building Damage Severity"
        bldg_group = folium.FeatureGroup(name=bldg_layer_name, show=False)
        for pt in bldg_points:
            color, _ = get_severity_color(pt.building_severity_score)
            _add_circle_marker(
                bldg_group,
                pt,
                color=color,
                focus_label="Building Severity",
                focus_value=format_score_value(pt.building_severity_score),
            )
        bldg_group.add_to(folium_map)
        layers_created.append(bldg_layer_name)

    # 4. Road Damage Severity layer (only if >= 1 plotted point has road score)
    road_points = [p for p in plotted if p.road_severity_score is not None]
    if road_points:
        road_layer_name = "Road Damage Severity"
        road_group = folium.FeatureGroup(name=road_layer_name, show=False)
        for pt in road_points:
            color, _ = get_severity_color(pt.road_severity_score)
            _add_circle_marker(
                road_group,
                pt,
                color=color,
                focus_label="Road Severity",
                focus_value=format_score_value(pt.road_severity_score),
            )
        road_group.add_to(folium_map)
        layers_created.append(road_layer_name)

    # 5. Relief Priority layer (kept strictly separate from physical damage severity)
    priority_points = [p for p in plotted if p.priority_score is not None]
    if priority_points:
        pri_layer_name = "Relief Priority Markers (Prototype Heuristic)"
        pri_group = folium.FeatureGroup(name=pri_layer_name, show=False)
        for pt in priority_points:
            color, tier_lbl = get_priority_color(pt.priority_tier)
            _add_circle_marker(
                pri_group,
                pt,
                color=color,
                focus_label="Relief Priority",
                focus_value=f"{format_score_value(pt.priority_score)} ({tier_lbl})",
                radius=10,
            )
        pri_group.add_to(folium_map)
        layers_created.append(pri_layer_name)

    # 6. Optional severity density layer (only if sufficient scored points exist)
    if include_heatmap:
        aggregation = add_severity_heatmap_layer(
            folium_map,
            plotted,
            min_points=cfg.min_points_for_heatmap,
        )
        if aggregation.eligible:
            layers_created.append(
                "Severity Density Zone [SIMULATED DATA]"
                if aggregation.contains_simulated
                else "Severity Density Zone (Point-Weighted)"
            )
        else:
            warnings.append(aggregation.reason)
    else:
        aggregation = AggregationEligibility(
            eligible=False,
            point_count=0,
            min_required_points=cfg.min_points_for_heatmap,
            contains_simulated=dataset.contains_simulated_data,
            reason="Severity density zone disabled by caller.",
        )

    # Fit bounds cleanly when multiple markers exist; preserve Odisha overview when empty
    coords = [
        [float(pt.latitude), float(pt.longitude)]
        for pt in plotted
        if pt.latitude is not None and pt.longitude is not None
    ]
    if len(coords) >= 2:
        folium_map.fit_bounds(coords, padding=(30, 30))
    elif len(coords) == 1:
        folium_map.location = coords[0]
        folium_map.zoom_start = max(cfg.default_zoom, 10)

    if layers_created:
        folium.LayerControl(collapsed=False).add_to(folium_map)

    folium_map.get_root().html.add_child(
        folium.Element(_build_legend_overlay_html(dataset, aggregation))
    )

    return MapBuildResult(
        folium_map=folium_map,
        dataset=dataset,
        aggregation=aggregation,
        layers_created=layers_created,
        tile_mode=tile_mode,
        warnings=warnings,
    )


def render_map_html(map_result: MapBuildResult) -> str:
    """Render a `MapBuildResult`'s Folium map into standalone HTML."""
    return str(map_result.folium_map.get_root().render())
