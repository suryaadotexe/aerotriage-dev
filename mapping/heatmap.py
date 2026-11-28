"""Geographic severity aggregation and heatmap safeguards for AeroTriage Odisha.

Prevents misleading heatmaps from sparse or simulated coordinates and ensures
locations without valid coordinates never contribute to spatial aggregation.
"""

from __future__ import annotations

import folium
from folium.plugins import HeatMap
from pydantic import BaseModel, ConfigDict

from mapping.map_data import LocationMapPoint
from schemas import DataOrigin


class AggregationEligibility(BaseModel):
    """Decision record indicating whether a spatial severity density layer may be rendered."""

    model_config = ConfigDict(extra="forbid")

    eligible: bool
    point_count: int
    min_required_points: int
    contains_simulated: bool
    reason: str


def evaluate_aggregation_eligibility(
    plotted_points: list[LocationMapPoint],
    *,
    min_points: int = 5,
) -> AggregationEligibility:
    """Check whether sufficient valid, scored points exist for spatial aggregation."""
    valid_scored = [
        p
        for p in plotted_points
        if p.coordinate_valid
        and p.latitude is not None
        and p.longitude is not None
        and p.combined_damage_severity is not None
    ]
    contains_sim = any(p.origin == DataOrigin.SIMULATED for p in valid_scored)
    count = len(valid_scored)

    if count < min_points:
        return AggregationEligibility(
            eligible=False,
            point_count=count,
            min_required_points=min_points,
            contains_simulated=contains_sim,
            reason=(
                f"Severity density zone disabled: {count} scored point(s) with valid "
                f"coordinates (minimum {min_points} required to prevent misleading interpolation)."
            ),
        )

    sim_note = (
        " Includes SIMULATED sample coordinates (not real disaster incidents)."
        if contains_sim
        else ""
    )
    return AggregationEligibility(
        eligible=True,
        point_count=count,
        min_required_points=min_points,
        contains_simulated=contains_sim,
        reason=(
            f"Severity density zone enabled across {count} scored point(s); "
            "represents point-weighted visual density only, not entire village boundaries."
            f"{sim_note}"
        ),
    )


def add_severity_heatmap_layer(
    folium_map: folium.Map,
    plotted_points: list[LocationMapPoint],
    *,
    min_points: int = 5,
) -> AggregationEligibility:
    """Attach an optional Folium HeatMap layer only when safeguards pass."""
    eligibility = evaluate_aggregation_eligibility(
        plotted_points, min_points=min_points
    )
    if not eligibility.eligible:
        return eligibility

    valid_scored = [
        p
        for p in plotted_points
        if p.coordinate_valid
        and p.latitude is not None
        and p.longitude is not None
        and p.combined_damage_severity is not None
    ]
    heat_data = [
        [
            float(p.latitude),
            float(p.longitude),
            max(0.05, float(p.combined_damage_severity) / 100.0),
        ]
        for p in valid_scored
    ]

    layer_name = (
        "Severity Density Zone [SIMULATED DATA]"
        if eligibility.contains_simulated
        else "Severity Density Zone (Point-Weighted)"
    )
    group = folium.FeatureGroup(name=layer_name, show=False)
    HeatMap(
        heat_data,
        min_opacity=0.35,
        radius=28,
        blur=18,
        gradient={
            0.25: "#16A34A",
            0.50: "#EAB308",
            0.75: "#EA580C",
            1.0: "#DC2626",
        },
    ).add_to(group)
    group.add_to(folium_map)
    return eligibility
