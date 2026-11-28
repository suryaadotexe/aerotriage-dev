"""Explainable prototype relief-priority scoring for AeroTriage Odisha.

Relief priority is a location-level decision-support heuristic kept strictly
separate from physical damage severity. Default weights and thresholds are
configurable design assumptions and are NOT scientifically validated.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from config import (
    AppConfig,
    ReliefPriorityThresholdsConfig,
    ScoringWeightsConfig,
    load_config,
)
from db.database import (
    list_assessments_for_location,
    list_human_verifications,
    list_media_for_location,
    save_damage_severity_assessment,
    save_relief_priority_assessment,
)
from schemas import (
    DamageSeverityScore,
    HumanVerificationRecord,
    ImageDamageAssessment,
    MediaRecord,
    ReliefPriorityScore,
    ReliefPriorityTier,
)
from scoring.explanations import build_priority_explanation
from scoring.severity import (
    PreparedEvidenceSummary,
    calculate_location_severity,
    calculate_road_severity,
    prepare_location_evidence,
)

PROTOTYPE_DISCLAIMER = (
    "Prototype decision-support heuristic only; configurable weights are not "
    "scientifically validated and must not replace authorised disaster-management decisions."
)


@dataclass(frozen=True)
class LocationScoringResult:
    """Combined persistence result from scoring and storing a location snapshot."""

    location_code: str
    severity: DamageSeverityScore
    relief_priority: ReliefPriorityScore
    severity_assessment_id: str
    priority_assessment_id: str


def assign_priority_tier(
    score: float | None,
    thresholds: ReliefPriorityThresholdsConfig | None = None,
) -> ReliefPriorityTier:
    """Map a 0-100 priority score onto configurable triage tiers."""
    if score is None:
        return ReliefPriorityTier.INSUFFICIENT_DATA
    cfg = thresholds or ReliefPriorityThresholdsConfig()
    if score >= cfg.critical_min_score:
        return ReliefPriorityTier.CRITICAL
    if score >= cfg.high_min_score:
        return ReliefPriorityTier.HIGH
    if score >= cfg.medium_min_score:
        return ReliefPriorityTier.MEDIUM
    return ReliefPriorityTier.LOW


def _compute_evidence_reliability_score(summary: PreparedEvidenceSummary) -> float:
    """Compute 0-100 reliability indicator from analysable share and human review state.

    Higher analysable and human-verified evidence yields a higher reliability
    score; poor image quality reduces reliability and never inflates severity.
    """
    if not summary.evidence_groups or summary.total_unique_media_count <= 0:
        return 0.0
    avg_group_reliability = sum(
        g.reliability_factor for g in summary.evidence_groups
    ) / len(summary.evidence_groups)
    analysable_ratio = summary.analysable_image_count / summary.total_unique_media_count
    return round(min(100.0, max(0.0, 100.0 * avg_group_reliability * analysable_ratio)), 2)


def calculate_relief_priority(
    location_code: str,
    image_assessments: list[ImageDamageAssessment],
    *,
    media_records: list[MediaRecord] | None = None,
    verifications: list[HumanVerificationRecord] | None = None,
    weights: ScoringWeightsConfig | None = None,
    thresholds: ReliefPriorityThresholdsConfig | None = None,
) -> ReliefPriorityScore:
    """Compute a transparent, configurable location-level relief priority score."""
    cfg_weights = weights or ScoringWeightsConfig()
    cfg_thresholds = thresholds or ReliefPriorityThresholdsConfig()

    summary = prepare_location_evidence(
        image_assessments,
        media_records=media_records,
        verifications=verifications,
    )
    severity = calculate_location_severity(
        image_assessments,
        media_records=media_records,
        verifications=verifications,
        weights=cfg_weights,
        min_analysable_evidence=cfg_thresholds.min_analysable_evidence,
    )
    road_res = calculate_road_severity(summary)

    has_damage_domain = (
        severity.building_severity_score is not None
        or severity.road_severity_score is not None
    )
    if (
        summary.analysable_image_count < cfg_thresholds.min_analysable_evidence
        or not has_damage_domain
    ):
        reason = (
            f"Location '{location_code}' lacks sufficient analysable evidence "
            f"({summary.analysable_image_count} analysable < {cfg_thresholds.min_analysable_evidence} required, "
            f"{summary.uncertain_image_count} uncertain, {summary.unusable_image_count} unusable); "
            "classified as insufficient_data."
        )
        structured = build_priority_explanation(
            component_values={
                "building_severity": None,
                "road_severity": None,
                "road_connectivity_disruption": None,
                "evidence_reliability": None,
            },
            component_weights={},
            weighted_contributions={},
            evidence_counts=summary.evidence_counts,
            quality_counts=summary.quality_counts,
            human_review_counts=summary.human_review_counts,
            missing_or_excluded_evidence=summary.missing_or_excluded_evidence,
            final_score=None,
            priority_tier=ReliefPriorityTier.INSUFFICIENT_DATA,
            plain_language=reason,
        )
        return ReliefPriorityScore(
            priority_score=None,
            priority_tier=ReliefPriorityTier.INSUFFICIENT_DATA,
            weights_used={},
            is_scientifically_validated=False,
            disclaimer=PROTOTYPE_DISCLAIMER,
            explanation=reason,
            structured_explanation=structured,
        )

    road_disruption_score: float | None = None
    if road_res.supporting_unit_count > 0:
        road_disruption_score = round(
            (road_res.blocked_unit_count / road_res.supporting_unit_count) * 100.0, 2
        )

    reliability_score = _compute_evidence_reliability_score(summary)

    component_values: dict[str, float | None] = {
        "building_severity": severity.building_severity_score,
        "road_severity": severity.road_severity_score,
        "road_connectivity_disruption": road_disruption_score,
        "evidence_reliability": reliability_score,
    }
    configured_map: dict[str, float] = {
        "building_severity": cfg_weights.priority_building_weight,
        "road_severity": cfg_weights.priority_road_severity_weight,
        "road_connectivity_disruption": cfg_weights.priority_road_blockage_weight,
        "evidence_reliability": cfg_weights.priority_evidence_reliability_weight,
    }

    active_weights = {
        key: weight
        for key, weight in configured_map.items()
        if component_values[key] is not None and weight > 0.0
    }
    active_sum = sum(active_weights.values())
    if active_sum <= 0.0:
        reason = (
            f"Location '{location_code}' has no non-zero active priority weights "
            "for available evidence components; classified as insufficient_data."
        )
        structured = build_priority_explanation(
            component_values=component_values,
            component_weights={},
            weighted_contributions={},
            evidence_counts=summary.evidence_counts,
            quality_counts=summary.quality_counts,
            human_review_counts=summary.human_review_counts,
            missing_or_excluded_evidence=summary.missing_or_excluded_evidence,
            final_score=None,
            priority_tier=ReliefPriorityTier.INSUFFICIENT_DATA,
            plain_language=reason,
        )
        return ReliefPriorityScore(
            priority_score=None,
            priority_tier=ReliefPriorityTier.INSUFFICIENT_DATA,
            weights_used={},
            is_scientifically_validated=False,
            disclaimer=PROTOTYPE_DISCLAIMER,
            explanation=reason,
            structured_explanation=structured,
        )

    normalized_weights = {
        key: round(weight / active_sum, 6) for key, weight in active_weights.items()
    }
    weighted_contributions = {
        key: round(normalized_weights[key] * float(component_values[key]), 4)
        for key in normalized_weights
    }
    priority_score = round(min(100.0, max(0.0, sum(weighted_contributions.values()))), 2)
    tier = assign_priority_tier(priority_score, cfg_thresholds)

    provisional_note = (
        " Provisional pending human review."
        if summary.human_review_counts.get("pending_review", 0) > 0
        else ""
    )
    plain = (
        f"Prototype relief priority {priority_score}/100 (tier={tier.value}) for "
        f"'{location_code}': building_severity={component_values['building_severity']}, "
        f"road_severity={component_values['road_severity']}, "
        f"road_connectivity_disruption={component_values['road_connectivity_disruption']}, "
        f"evidence_reliability={reliability_score}.{provisional_note}"
    )

    structured = build_priority_explanation(
        component_values=component_values,
        component_weights=normalized_weights,
        weighted_contributions=weighted_contributions,
        evidence_counts={
            **summary.evidence_counts,
            "road_blocked_units": road_res.blocked_unit_count,
            "road_supporting_units": road_res.supporting_unit_count,
        },
        quality_counts=summary.quality_counts,
        human_review_counts=summary.human_review_counts,
        missing_or_excluded_evidence=summary.missing_or_excluded_evidence,
        final_score=priority_score,
        priority_tier=tier,
        plain_language=plain,
    )

    return ReliefPriorityScore(
        priority_score=priority_score,
        priority_tier=tier,
        weights_used=normalized_weights,
        is_scientifically_validated=False,
        disclaimer=PROTOTYPE_DISCLAIMER,
        explanation=plain,
        structured_explanation=structured,
    )


def score_location_and_persist(
    location_code: str,
    *,
    db_path: Path | str | None = None,
    config: AppConfig | None = None,
    weights: ScoringWeightsConfig | None = None,
    thresholds: ReliefPriorityThresholdsConfig | None = None,
    assessed_at: datetime | None = None,
) -> LocationScoringResult:
    """Evaluate a persisted location and append historical severity & priority snapshots."""
    cfg = config or load_config()
    eff_weights = weights or cfg.scoring_weights
    eff_thresholds = thresholds or cfg.priority_thresholds

    media_records = list_media_for_location(location_code, db_path, config=cfg)
    assessments = list_assessments_for_location(location_code, db_path, config=cfg)
    verifications = list_human_verifications(
        db_path, location_code=location_code, config=cfg
    )

    severity = calculate_location_severity(
        assessments,
        media_records=media_records,
        verifications=verifications,
        weights=eff_weights,
        min_analysable_evidence=eff_thresholds.min_analysable_evidence,
    )
    priority = calculate_relief_priority(
        location_code,
        assessments,
        media_records=media_records,
        verifications=verifications,
        weights=eff_weights,
        thresholds=eff_thresholds,
    )

    sev_id = save_damage_severity_assessment(
        location_code,
        severity,
        db_path,
        assessed_at=assessed_at,
        config=cfg,
    )
    pri_id = save_relief_priority_assessment(
        location_code,
        priority,
        db_path,
        severity_assessment_id=sev_id,
        assessed_at=assessed_at,
        config=cfg,
    )

    return LocationScoringResult(
        location_code=location_code,
        severity=severity,
        relief_priority=priority,
        severity_assessment_id=sev_id,
        priority_assessment_id=pri_id,
    )
