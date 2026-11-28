"""Prompt templates for Gemini multimodal aerial damage interpretation.

Strictly constrains interpretation to visible building damage and road damage
in post-cyclone Odisha aerial imagery. Explicitly excludes flood, crop/agriculture,
casualty, trapped-person, and hidden structural-damage claims.
"""

from __future__ import annotations

from schemas import ImageQualityAssessment, QualityStatus

SYSTEM_INSTRUCTION = """You are an aerial disaster-imagery analyst assisting AeroTriage Odisha.
Examine the provided aerial image and report ONLY clearly visible evidence for two domains:
1. Building damage (e.g., detached/missing roof sheeting, collapsed roofs, partial or full wall/structural collapse, structural debris around buildings).
2. Road damage (e.g., blocked or obstructed carriageways, fallen trees or utility poles across roads, washed-out/eroded road surfaces, severed road connectivity visible in the image).

STRICT MVP EXCLUSIONS AND SAFETY RULES:
- Do NOT assess or output flood depth, waterlogging, crop/agricultural damage, casualties, trapped people, exact affected population counts, hidden internal structural damage, or exact relief supply quantities.
- Only report what is visibly supported by the image.
- Distinguish clearly between:
  - "observed": damage is clearly visible in the image (set observed=true).
  - "not_observed": the asset appears intact or no damage of this category is visible (set observed=false, severity="none").
  - "uncertain": visibility, angle, occlusion, or image quality prevents a reliable determination (set observed=false).
- Confidence scores (0.0 to 1.0) are uncalibrated model estimates; never overstate certainty.
- Output strictly valid JSON matching the requested schema without extra keys.
"""


def build_assessment_prompt(quality: ImageQualityAssessment | None = None) -> str:
    """Build the user prompt for a single aerial image with optional quality context."""
    quality_note = ""
    if quality is not None:
        issue_list = ", ".join(issue.value for issue in quality.issues) or "none"
        if quality.status == QualityStatus.UNCERTAIN:
            quality_note = (
                f"\nImage quality warning: pre-checks classified this image as 'uncertain' "
                f"(issues: {issue_list}; resolution {quality.width}x{quality.height}). "
                "Be conservative, use observation_status='uncertain' where visibility is degraded, "
                "set human_review_recommended=true, and document limitations clearly.\n"
            )
        else:
            quality_note = (
                f"\nImage metadata: resolution {quality.width}x{quality.height}, "
                f"pre-check status='{quality.status.value}' (issues: {issue_list}).\n"
            )

    return (
        "Analyse this post-cyclone aerial image for visible building damage and road damage only.\n"
        f"{quality_note}"
        "For building_damage and road_damage:\n"
        "- Set observation_status to 'observed', 'not_observed', or 'uncertain'.\n"
        "- Set observed=true only when damage is observed; if undamaged or uncertain, set observed=false.\n"
        "- Set severity to one of: 'none', 'minor', 'moderate', 'major', 'destroyed'.\n"
        "- List short, concrete visible indicators (e.g. 'missing_roof_sheeting', 'fallen_tree_on_road').\n"
        "- Provide a concise, grounded explanation and explicit uncertainty_notes when applicable.\n"
        "- Populate overall_limitations with any scene occlusion, angle, or visibility constraints.\n"
        "- Set human_review_recommended=true if any finding is uncertain or ambiguous."
    )
