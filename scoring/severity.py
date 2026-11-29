"""Explainable building and road damage severity scoring for AeroTriage Odisha.

Damage severity measures visible physical damage supported by analysable
evidence, strictly limited to building damage and road damage. It is kept
separate from location-level relief priority and never treats missing or
unusable imagery as zero damage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config import ScoringWeightsConfig
from schemas import (
    DamageSeverityLevel,
    DamageSeverityScore,
    HumanVerificationRecord,
    ImageDamageAssessment,
    MediaRecord,
    QualityStatus,
    VerificationStatus,
)
from scoring.explanations import build_severity_explanation


# Single authoritative mapping from ordered severity labels to 0-4 numeric values.
SEVERITY_NUMERIC_MAP: dict[DamageSeverityLevel, int] = {
    DamageSeverityLevel.NONE: 0,
    DamageSeverityLevel.MINOR: 1,
    DamageSeverityLevel.MODERATE: 2,
    DamageSeverityLevel.MAJOR: 3,
    DamageSeverityLevel.DESTROYED: 4,
}
SEVERITY_MAX_NUMERIC: int = 4


def severity_to_numeric(level: DamageSeverityLevel) -> int:
    """Convert a DamageSeverityLevel to its 0-4 ordinal integer value."""
    if level is None:
        raise ValueError("Missing severity (None) cannot be converted to a numeric level.")
    return SEVERITY_NUMERIC_MAP[level]


def severity_to_score_100(level: DamageSeverityLevel) -> float:
    """Normalise a DamageSeverityLevel onto a 0-100 scale (0, 25, 50, 75, 100)."""
    return round((severity_to_numeric(level) / SEVERITY_MAX_NUMERIC) * 100.0, 4)


@dataclass(frozen=True)
class EvidenceGroup:
    """Aggregated analysable evidence unit (one still image or one video pass)."""

    group_key: str
    is_video_group: bool
    source_image_count: int
    building_score_100: float | None
    road_score_100: float | None
    road_blocked: bool | None
    reliability_factor: float


@dataclass
class PreparedEvidenceSummary:
    """Audited evidence breakdown separating analysable, uncertain, unusable, and review states."""

    evidence_groups: list[EvidenceGroup] = field(default_factory=list)
    analysable_image_count: int = 0
    uncertain_image_count: int = 0
    unusable_image_count: int = 0
    total_unique_media_count: int = 0
    video_frames_collapsed_count: int = 0
    video_groups_count: int = 0
    human_review_counts: dict[str, int] = field(default_factory=dict)
    missing_or_excluded_evidence: list[str] = field(default_factory=list)

    @property
    def evidence_counts(self) -> dict[str, int]:
        return {
            "total_unique_media": self.total_unique_media_count,
            "independent_evidence_units": len(self.evidence_groups),
            "video_groups": self.video_groups_count,
            "video_frames_collapsed": self.video_frames_collapsed_count,
        }

    @property
    def quality_counts(self) -> dict[str, int]:
        return {
            "analysable": self.analysable_image_count,
            "uncertain": self.uncertain_image_count,
            "unusable": self.unusable_image_count,
        }


@dataclass(frozen=True)
class DomainSeveritySummary:
    """Independent aggregation output for one damage domain (building or road)."""

    score_100: float | None
    supporting_unit_count: int
    blocked_unit_count: int = 0


def _latest_assessments_by_media(
    image_assessments: list[ImageDamageAssessment],
) -> list[ImageDamageAssessment]:
    """Keep only the latest assessment per media_id to avoid duplicate scoring."""
    latest: dict[str, ImageDamageAssessment] = {}
    for item in sorted(
        image_assessments, key=lambda a: (a.created_at, a.assessment_id)
    ):
        latest[item.media_id] = item
    return list(latest.values())


def _latest_verifications_by_assessment(
    verifications: list[HumanVerificationRecord] | None,
) -> dict[str, HumanVerificationRecord]:
    if not verifications:
        return {}
    latest: dict[str, HumanVerificationRecord] = {}
    for rec in sorted(verifications, key=lambda v: (v.reviewed_at, v.verification_id)):
        latest[rec.assessment_id] = rec
    return latest


def prepare_location_evidence(
    image_assessments: list[ImageDamageAssessment],
    *,
    media_records: list[MediaRecord] | None = None,
    verifications: list[HumanVerificationRecord] | None = None,
) -> PreparedEvidenceSummary:
    """Group and audit assessments by quality, human verification, and video origin."""
    deduped = _latest_assessments_by_media(image_assessments)
    ver_map = _latest_verifications_by_assessment(verifications)
    media_map = {m.media_id: m for m in (media_records or [])}

    review_counts: dict[str, int] = {
        "pending_review": 0,
        "approved": 0,
        "overridden": 0,
        "rejected_unusable": 0,
        "unreviewed_analysable": 0,
    }
    excluded: list[str] = []
    analysable_count = 0
    uncertain_count = 0
    unusable_count = 0

    grouped_entries: dict[str, list[dict[str, object]]] = {}

    for assessment in deduped:
        ver = ver_map.get(assessment.assessment_id)
        if ver is not None:
            review_counts[ver.status.value] = review_counts.get(ver.status.value, 0) + 1
        elif assessment.human_review_required:
            review_counts["pending_review"] += 1
        else:
            review_counts["unreviewed_analysable"] += 1

        # 1. Rejected or unusable quality must never contribute damage evidence
        if ver is not None and ver.status == VerificationStatus.REJECTED_UNUSABLE:
            unusable_count += 1
            excluded.append(
                f"{assessment.media_id}: excluded (human reviewer rejected as unusable)"
            )
            continue

        if assessment.quality.status == QualityStatus.UNUSABLE:
            unusable_count += 1
            reason = assessment.assessment_skipped_reason or "unusable image quality"
            excluded.append(f"{assessment.media_id}: excluded ({reason})")
            continue

        # 2. Failed AI inference must never count as valid analysable damage evidence
        if assessment.assessment_status == "failed":
            excluded.append(
                f"{assessment.media_id}: AI assessment failed ({assessment.error_message or 'unknown error'})"
            )
            continue

        # 3. Uncertain imagery is counted separately and NOT silently treated as analysable
        if assessment.quality.status == QualityStatus.UNCERTAIN:
            uncertain_count += 1
            excluded.append(
                f"{assessment.media_id}: uncertain quality excluded from analysable damage average (human review required)"
            )
            continue

        # 4. Provisional assessments awaiting human verification must not drive automatic severity/priority
        is_human_verified = ver is not None and ver.status in {
            VerificationStatus.APPROVED,
            VerificationStatus.OVERRIDDEN,
        }
        if assessment.human_review_required and not is_human_verified:
            excluded.append(
                f"{assessment.media_id}: pending human verification — provisional AI findings "
                "excluded from automated severity and priority scoring until reviewed"
            )
            continue

        # 4. Analysable evidence (apply human overrides if OVERRIDDEN while preserving stored AI output)
        analysable_count += 1

        building_sev: DamageSeverityLevel | None = (
            assessment.building_damage.severity
            if assessment.building_damage is not None
            and assessment.building_damage.observation_status != "uncertain"
            else None
        )
        road_sev: DamageSeverityLevel | None = (
            assessment.road_damage.severity
            if assessment.road_damage is not None
            and assessment.road_damage.observation_status != "uncertain"
            else None
        )
        road_blocked: bool | None = (
            assessment.road_damage.blocked_or_impassable
            if assessment.road_damage is not None
            and assessment.road_damage.observation_status != "uncertain"
            else None
        )

        if ver is not None and ver.status == VerificationStatus.OVERRIDDEN:
            if ver.building_severity_override is not None:
                building_sev = ver.building_severity_override
            if ver.road_severity_override is not None:
                road_sev = ver.road_severity_override

        if building_sev is None:
            excluded.append(
                f"{assessment.media_id}: building observation missing (excluded from building average, not treated as none)"
            )
        if road_sev is None:
            excluded.append(
                f"{assessment.media_id}: road observation missing (excluded from road average, not treated as none)"
            )

        if ver is not None and ver.status in {
            VerificationStatus.APPROVED,
            VerificationStatus.OVERRIDDEN,
        }:
            reliability = 1.0
        else:
            reliability = 0.75

        media_rec = media_map.get(assessment.media_id)
        if (
            media_rec is not None
            and media_rec.media_type == "video_frame"
            and media_rec.source_video_path
        ):
            group_key = f"video:{media_rec.source_video_path}"
            is_video = True
        else:
            group_key = f"media:{assessment.media_id}"
            is_video = False

        grouped_entries.setdefault(group_key, []).append(
            {
                "is_video": is_video,
                "building_score": (
                    severity_to_score_100(building_sev)
                    if building_sev is not None
                    else None
                ),
                "road_score": (
                    severity_to_score_100(road_sev) if road_sev is not None else None
                ),
                "road_blocked": road_blocked,
                "reliability": reliability,
            }
        )

    evidence_groups: list[EvidenceGroup] = []
    video_groups_count = 0
    video_frames_collapsed = 0

    for group_key, items in grouped_entries.items():
        is_video = bool(items[0]["is_video"])
        if is_video:
            video_groups_count += 1
            if len(items) > 1:
                video_frames_collapsed += len(items) - 1

        b_scores = [
            float(i["building_score"]) for i in items if i["building_score"] is not None
        ]
        r_scores = [float(i["road_score"]) for i in items if i["road_score"] is not None]
        r_blocks = [bool(i["road_blocked"]) for i in items if i["road_blocked"] is not None]
        rels = [float(i["reliability"]) for i in items]

        evidence_groups.append(
            EvidenceGroup(
                group_key=group_key,
                is_video_group=is_video,
                source_image_count=len(items),
                building_score_100=(
                    round(sum(b_scores) / len(b_scores), 2) if b_scores else None
                ),
                road_score_100=(
                    round(sum(r_scores) / len(r_scores), 2) if r_scores else None
                ),
                road_blocked=(any(r_blocks) if r_blocks else None),
                reliability_factor=sum(rels) / len(rels),
            )
        )

    if video_groups_count > 0:
        excluded.append(
            f"Video-frame grouping active: {video_groups_count} video pass(es) aggregated so repeated frames do not count as independent ground-truth incidents."
        )
    if len(evidence_groups) > 1:
        excluded.append(
            "Note: cross-image spatial deduplication across separate still photos is not yet implemented."
        )

    return PreparedEvidenceSummary(
        evidence_groups=evidence_groups,
        analysable_image_count=analysable_count,
        uncertain_image_count=uncertain_count,
        unusable_image_count=unusable_count,
        total_unique_media_count=len(deduped),
        video_frames_collapsed_count=video_frames_collapsed,
        video_groups_count=video_groups_count,
        human_review_counts=review_counts,
        missing_or_excluded_evidence=excluded,
    )


def calculate_building_severity(
    summary: PreparedEvidenceSummary,
) -> DomainSeveritySummary:
    """Aggregate building damage severity independently across valid evidence units."""
    scores = [
        g.building_score_100
        for g in summary.evidence_groups
        if g.building_score_100 is not None
    ]
    if not scores:
        return DomainSeveritySummary(score_100=None, supporting_unit_count=0)
    return DomainSeveritySummary(
        score_100=round(sum(scores) / len(scores), 2),
        supporting_unit_count=len(scores),
    )


def calculate_road_severity(
    summary: PreparedEvidenceSummary,
) -> DomainSeveritySummary:
    """Aggregate road damage severity independently across valid evidence units."""
    scores = [
        g.road_score_100 for g in summary.evidence_groups if g.road_score_100 is not None
    ]
    blocked_count = sum(1 for g in summary.evidence_groups if g.road_blocked is True)
    if not scores:
        return DomainSeveritySummary(
            score_100=None,
            supporting_unit_count=0,
            blocked_unit_count=blocked_count,
        )
    return DomainSeveritySummary(
        score_100=round(sum(scores) / len(scores), 2),
        supporting_unit_count=len(scores),
        blocked_unit_count=blocked_count,
    )


def calculate_location_severity(
    image_assessments: list[ImageDamageAssessment],
    *,
    media_records: list[MediaRecord] | None = None,
    verifications: list[HumanVerificationRecord] | None = None,
    weights: ScoringWeightsConfig | None = None,
    min_analysable_evidence: int = 1,
) -> DamageSeverityScore:
    """Calculate building, road, and combined location damage severity with full explanation."""
    cfg_weights = weights or ScoringWeightsConfig()
    summary = prepare_location_evidence(
        image_assessments,
        media_records=media_records,
        verifications=verifications,
    )

    building_res = calculate_building_severity(summary)
    road_res = calculate_road_severity(summary)

    has_domain_evidence = (
        building_res.score_100 is not None or road_res.score_100 is not None
    )
    if summary.analysable_image_count < min_analysable_evidence or not has_domain_evidence:
        reason = (
            f"Insufficient analysable evidence ({summary.analysable_image_count} analysable, "
            f"{summary.uncertain_image_count} uncertain, {summary.unusable_image_count} unusable); "
            "combined damage severity withheld (None) rather than assumed zero."
        )
        structured = build_severity_explanation(
            component_values={
                "building_severity": None,
                "road_severity": None,
            },
            component_weights={},
            weighted_contributions={},
            evidence_counts=summary.evidence_counts,
            quality_counts=summary.quality_counts,
            human_review_counts=summary.human_review_counts,
            missing_or_excluded_evidence=summary.missing_or_excluded_evidence,
            final_score=None,
            plain_language=reason,
        )
        return DamageSeverityScore(
            building_severity_score=None,
            road_severity_score=None,
            combined_damage_severity=None,
            analysable_image_count=summary.analysable_image_count,
            uncertain_image_count=summary.uncertain_image_count,
            unusable_image_count=summary.unusable_image_count,
            explanation=reason,
            structured_explanation=structured,
        )

    raw_active_weights: dict[str, float] = {}
    component_values: dict[str, float | None] = {
        "building_severity": building_res.score_100,
        "road_severity": road_res.score_100,
    }
    if building_res.score_100 is not None:
        raw_active_weights["building_severity"] = cfg_weights.building_severity_weight
    if road_res.score_100 is not None:
        raw_active_weights["road_severity"] = cfg_weights.road_severity_weight

    active_sum = sum(raw_active_weights.values())
    if active_sum <= 0:
        raise ValueError("Active severity weights sum to zero; cannot combine scores.")

    norm_weights = {k: round(v / active_sum, 6) for k, v in raw_active_weights.items()}
    contributions = {
        k: round(norm_weights[k] * float(component_values[k]), 4)
        for k in norm_weights
    }
    combined = round(sum(contributions.values()), 2)

    provisional_note = (
        " Results are provisional while human reviews remain pending."
        if summary.human_review_counts.get("pending_review", 0) > 0
        else ""
    )
    plain = (
        f"Combined damage severity {combined}/100 from {len(summary.evidence_groups)} "
        f"evidence unit(s) ({summary.analysable_image_count} analysable, "
        f"{summary.uncertain_image_count} uncertain excluded, "
        f"{summary.unusable_image_count} unusable excluded): "
        f"building={building_res.score_100}, road={road_res.score_100}.{provisional_note}"
    )
    structured = build_severity_explanation(
        component_values=component_values,
        component_weights=norm_weights,
        weighted_contributions=contributions,
        evidence_counts={
            **summary.evidence_counts,
            "building_supporting_units": building_res.supporting_unit_count,
            "road_supporting_units": road_res.supporting_unit_count,
        },
        quality_counts=summary.quality_counts,
        human_review_counts=summary.human_review_counts,
        missing_or_excluded_evidence=summary.missing_or_excluded_evidence,
        final_score=combined,
        plain_language=plain,
    )

    return DamageSeverityScore(
        building_severity_score=building_res.score_100,
        road_severity_score=road_res.score_100,
        combined_damage_severity=combined,
        analysable_image_count=summary.analysable_image_count,
        uncertain_image_count=summary.uncertain_image_count,
        unusable_image_count=summary.unusable_image_count,
        explanation=plain,
        structured_explanation=structured,
    )
