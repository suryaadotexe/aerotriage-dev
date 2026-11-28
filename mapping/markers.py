"""Severity legend, marker styling, and sanitized popup/tooltip builders."""

from __future__ import annotations

import html
from dataclasses import dataclass

from mapping.map_data import LocationMapPoint
from schemas import DataOrigin, ReliefPriorityTier


@dataclass(frozen=True)
class SeverityLegendBand:
    """Single band in the AQI-style damage severity colour legend."""

    label: str
    color_hex: str
    min_score: float | None
    max_score: float | None


SEVERITY_LEGEND: tuple[SeverityLegendBand, ...] = (
    SeverityLegendBand("Major / Severe (75–100)", "#DC2626", 75.0, 100.0),
    SeverityLegendBand("Moderate (50–74)", "#EA580C", 50.0, 74.99),
    SeverityLegendBand("Minor (25–49)", "#EAB308", 25.0, 49.99),
    SeverityLegendBand("None / Minimal (0–24)", "#16A34A", 0.0, 24.99),
    SeverityLegendBand("Insufficient evidence / Not available", "#6B7280", None, None),
)

PRIORITY_TIER_COLORS: dict[ReliefPriorityTier, tuple[str, str]] = {
    ReliefPriorityTier.CRITICAL: ("#991B1B", "Critical"),
    ReliefPriorityTier.HIGH: ("#EA580C", "High"),
    ReliefPriorityTier.MEDIUM: ("#CA8A04", "Medium"),
    ReliefPriorityTier.LOW: ("#0D9488", "Low"),
    ReliefPriorityTier.INSUFFICIENT_DATA: ("#6B7280", "Insufficient data"),
}


def get_severity_color(score: float | None) -> tuple[str, str]:
    """Map a 0-100 severity score (or None) to an AQI-style hex colour and label."""
    if score is None:
        return "#6B7280", "Not available (Insufficient evidence)"
    if score >= 75.0:
        return "#DC2626", "Major / Severe (75–100)"
    if score >= 50.0:
        return "#EA580C", "Moderate (50–74)"
    if score >= 25.0:
        return "#EAB308", "Minor (25–49)"
    return "#16A34A", "None / Minimal (0–24)"


def get_priority_color(tier: ReliefPriorityTier) -> tuple[str, str]:
    """Map a ReliefPriorityTier to its distinct prototype-priority colour and label."""
    return PRIORITY_TIER_COLORS.get(tier, ("#6B7280", "Insufficient data"))


def format_score_value(score: float | None, *, unit: str = "/100") -> str:
    """Format an optional score without ever substituting zero for missing evidence."""
    if score is None:
        return "Not available (Insufficient evidence)"
    return f"{score:.1f}{unit}"


def build_marker_tooltip(
    point: LocationMapPoint,
    *,
    focus_label: str,
    focus_value: str,
) -> str:
    """Create a concise HTML-escaped tooltip preserving provenance and focus metric."""
    prefix = "[SIMULATED] " if point.origin == DataOrigin.SIMULATED else ""
    safe_area = html.escape(point.area_name)
    safe_code = html.escape(point.location_code)
    safe_label = html.escape(focus_label)
    safe_value = html.escape(focus_value)
    return f"{prefix}{safe_area} ({safe_code}) — {safe_label}: {safe_value}"


def build_marker_popup_html(point: LocationMapPoint) -> str:
    """Render sanitized HTML popup separating damage severity from relief priority.

    Never exposes API keys, environment details, or internal OS file paths.
    """
    area = html.escape(point.area_name)
    code = html.escape(point.location_code)
    district = html.escape(point.district)

    if point.origin == DataOrigin.SIMULATED:
        provenance_html = (
            "<div style='background:#FEF3C7;color:#92400E;padding:4px 6px;"
            "border-left:3px solid #D97706;margin-bottom:6px;font-size:11px;'>"
            "<strong>SIMULATED SAMPLE DATA</strong> — Illustrative coordinates only; "
            "not a real disaster incident.</div>"
        )
    else:
        coord_src = html.escape(point.coordinate_source or "user_supplied")
        provenance_html = (
            "<div style='background:#DBEAFE;color:#1E40AF;padding:4px 6px;"
            "border-left:3px solid #2563EB;margin-bottom:6px;font-size:11px;'>"
            f"<strong>UPLOADED RECORD</strong> (Coordinate source: {coord_src})</div>"
        )

    bldg_str = html.escape(format_score_value(point.building_severity_score))
    road_str = html.escape(format_score_value(point.road_severity_score))
    comb_str = html.escape(format_score_value(point.combined_damage_severity))
    pri_str = html.escape(format_score_value(point.priority_score))
    _, pri_tier_label = get_priority_color(point.priority_tier)
    pri_tier_safe = html.escape(pri_tier_label)

    review_label = html.escape(point.human_review_status.replace("_", " ").title())
    evidence_str = (
        f"Analysable: {point.analysable_image_count} | "
        f"Uncertain: {point.uncertain_image_count} | "
        f"Unusable: {point.unusable_image_count}"
    )

    refs_preview = ", ".join(html.escape(r) for r in point.media_references[:3])
    if len(point.media_references) > 3:
        refs_preview += f" (+{len(point.media_references) - 3} more)"
    if not refs_preview:
        refs_preview = "None recorded"

    if point.street_view.available and point.street_view.url:
        sv_url = html.escape(point.street_view.url, quote=True)
        sv_html = (
            f"<a href='{sv_url}' target='_blank' rel='noopener noreferrer'>"
            "Open External Street-Level View (Google Maps)</a>"
            "<div style='font-size:10px;color:#4B5563;'>External map action; "
            "street-level imagery availability is not guaranteed.</div>"
        )
    else:
        reason = html.escape(
            point.street_view.unavailable_reason or "Street-level link unavailable."
        )
        sv_html = f"<span style='color:#6B7280;font-size:11px;'>{reason}</span>"

    return (
        "<div style='font-family:sans-serif;font-size:12px;min-width:250px;max-width:320px;'>"
        f"{provenance_html}"
        f"<div style='font-weight:700;font-size:13px;'>{area}</div>"
        f"<div style='color:#4B5563;margin-bottom:6px;'>Code: {code} | District: {district}</div>"
        "<div style='border-top:1px solid #E5E7EB;padding-top:4px;margin-bottom:4px;'>"
        "<strong>Physical Damage Severity (Analysable Evidence)</strong><br/>"
        f"Building severity: {bldg_str}<br/>"
        f"Road severity: {road_str}<br/>"
        f"Combined severity: {comb_str}</div>"
        "<div style='border-top:1px solid #E5E7EB;padding-top:4px;margin-bottom:4px;'>"
        "<strong>Relief Priority (Prototype Heuristic — Unvalidated)</strong><br/>"
        f"Priority score: {pri_str}<br/>"
        f"Priority tier: {pri_tier_safe}</div>"
        "<div style='border-top:1px solid #E5E7EB;padding-top:4px;margin-bottom:4px;'>"
        f"<strong>Evidence:</strong> {html.escape(evidence_str)}<br/>"
        f"<strong>Human review:</strong> {review_label} "
        f"(verified={point.verified_count}, pending={point.pending_review_count})<br/>"
        f"<strong>Media refs:</strong> {refs_preview}</div>"
        f"<div style='border-top:1px solid #E5E7EB;padding-top:4px;'>{sv_html}</div>"
        "</div>"
    )
