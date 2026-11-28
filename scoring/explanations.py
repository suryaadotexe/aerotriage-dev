"""Structured and plain-language explanation builders for AeroTriage Odisha scores."""

from __future__ import annotations

from schemas import ReliefPriorityTier, ScoreExplanation


def build_severity_explanation(
    *,
    component_values: dict[str, float | None],
    component_weights: dict[str, float],
    weighted_contributions: dict[str, float],
    evidence_counts: dict[str, int],
    quality_counts: dict[str, int],
    human_review_counts: dict[str, int],
    missing_or_excluded_evidence: list[str],
    final_score: float | None,
    plain_language: str,
) -> ScoreExplanation:
    """Build a structured explanation record for a location-level DamageSeverityScore."""
    return ScoreExplanation(
        score_kind="damage_severity",
        component_values=component_values,
        component_weights=component_weights,
        weighted_contributions=weighted_contributions,
        evidence_counts=evidence_counts,
        quality_counts=quality_counts,
        human_review_counts=human_review_counts,
        missing_or_excluded_evidence=missing_or_excluded_evidence,
        final_score=final_score,
        priority_tier=None,
        plain_language_explanation=plain_language,
    )


def build_priority_explanation(
    *,
    component_values: dict[str, float | None],
    component_weights: dict[str, float],
    weighted_contributions: dict[str, float],
    evidence_counts: dict[str, int],
    quality_counts: dict[str, int],
    human_review_counts: dict[str, int],
    missing_or_excluded_evidence: list[str],
    final_score: float | None,
    priority_tier: ReliefPriorityTier,
    plain_language: str,
) -> ScoreExplanation:
    """Build a structured explanation record for a location-level ReliefPriorityScore."""
    return ScoreExplanation(
        score_kind="relief_priority",
        component_values=component_values,
        component_weights=component_weights,
        weighted_contributions=weighted_contributions,
        evidence_counts=evidence_counts,
        quality_counts=quality_counts,
        human_review_counts=human_review_counts,
        missing_or_excluded_evidence=missing_or_excluded_evidence,
        final_score=final_score,
        priority_tier=priority_tier,
        plain_language_explanation=plain_language,
    )
