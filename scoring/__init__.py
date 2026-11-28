"""Explainable damage severity and prototype relief-priority scoring package."""

from scoring.explanations import (
    build_priority_explanation,
    build_severity_explanation,
)
from scoring.relief_priority import (
    PROTOTYPE_DISCLAIMER,
    LocationScoringResult,
    assign_priority_tier,
    calculate_relief_priority,
    score_location_and_persist,
)
from scoring.severity import (
    SEVERITY_MAX_NUMERIC,
    SEVERITY_NUMERIC_MAP,
    DomainSeveritySummary,
    EvidenceGroup,
    PreparedEvidenceSummary,
    calculate_building_severity,
    calculate_location_severity,
    calculate_road_severity,
    prepare_location_evidence,
    severity_to_numeric,
    severity_to_score_100,
)

__all__ = [
    "DomainSeveritySummary",
    "EvidenceGroup",
    "LocationScoringResult",
    "PROTOTYPE_DISCLAIMER",
    "PreparedEvidenceSummary",
    "SEVERITY_MAX_NUMERIC",
    "SEVERITY_NUMERIC_MAP",
    "assign_priority_tier",
    "build_priority_explanation",
    "build_severity_explanation",
    "calculate_building_severity",
    "calculate_location_severity",
    "calculate_relief_priority",
    "calculate_road_severity",
    "prepare_location_evidence",
    "score_location_and_persist",
    "severity_to_numeric",
    "severity_to_score_100",
]
