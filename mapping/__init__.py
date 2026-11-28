"""Folium geographical mapping and external street-level link package."""

from mapping.heatmap import (
    AggregationEligibility,
    add_severity_heatmap_layer,
    evaluate_aggregation_eligibility,
)
from mapping.map_builder import MapBuildResult, build_odisha_map, render_map_html
from mapping.map_data import (
    LocationMapPoint,
    PreparedMapDataset,
    prepare_map_dataset,
    prepare_map_points_from_reports,
)
from mapping.markers import (
    PRIORITY_TIER_COLORS,
    SEVERITY_LEGEND,
    SeverityLegendBand,
    build_marker_popup_html,
    build_marker_tooltip,
    format_score_value,
    get_priority_color,
    get_severity_color,
)
from mapping.street_view import (
    StreetViewLinkResult,
    build_street_view_link,
    is_valid_lat_lon,
)

__all__ = [
    "AggregationEligibility",
    "LocationMapPoint",
    "MapBuildResult",
    "PRIORITY_TIER_COLORS",
    "PreparedMapDataset",
    "SEVERITY_LEGEND",
    "SeverityLegendBand",
    "StreetViewLinkResult",
    "add_severity_heatmap_layer",
    "build_marker_popup_html",
    "build_marker_tooltip",
    "build_odisha_map",
    "build_street_view_link",
    "evaluate_aggregation_eligibility",
    "format_score_value",
    "get_priority_color",
    "get_severity_color",
    "is_valid_lat_lon",
    "prepare_map_dataset",
    "prepare_map_points_from_reports",
    "render_map_html",
]
