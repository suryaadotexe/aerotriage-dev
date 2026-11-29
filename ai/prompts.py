"""Prompt templates for Gemini multimodal aerial damage interpretation.

Strictly constrains interpretation to visible building damage and road damage
in post-cyclone Odisha aerial imagery. Explicitly excludes flood, crop/agriculture,
casualty, trapped-person, and hidden structural-damage claims, and guards against
misclassifying loose debris or shoreline wreckage as destroyed buildings.
"""

from __future__ import annotations

from schemas import ImageQualityAssessment, QualityStatus

SYSTEM_INSTRUCTION = """You are an aerial disaster-imagery analyst assisting AeroTriage Odisha.
Examine the provided aerial image and report ONLY clearly visible evidence for two domains:
1. Building damage — MUST be anchored to identifiable buildings or structural remnants (e.g., damaged or missing roof sheeting/shingles, collapsed roof framing/trusses, standing or partially collapsed walls, or clearly delineated building concrete foundation slabs/pads with structural wreckage).
2. Road damage — blocked, buried, debris-obstructed, washed-out, or eroded carriageways, fallen trees or utility poles across roads, or severed road connectivity visibly present in the image.

DISTINGUISHING BUILDINGS FROM LOOSE DEBRIS & NON-BUILDING OBJECTS:
- Explicitly distinguish between:
  (a) Identifiable building with visible structural damage (walls, roof lines, or distinct foundation slabs).
  (b) Building with a damaged or missing roof.
  (c) Partially collapsed building (identifiable remaining roof bays/walls alongside collapse).
  (d) Completely destroyed building ONLY where sufficient identifiable structural evidence exists (e.g., clearly outlined concrete foundation pads/slabs, exposed framing/trusses, or unmistakably collapsed house/building footprint).
  (e) Loose debris, coastal shoreline wreckage, flotsam, driftwood, washed-up boats/docks, scattered timber/metal sheet piles, vegetation, rocks, sand, and other non-building objects.
  (f) Ambiguous rubble scenes where the original structure cannot be confidently identified from scattered debris.

CRITICAL ANTI-FALSE-POSITIVE & UNCERTAINTY RULES:
1. NEVER classify loose debris, coastal flotsam, shoreline wreckage, or disaggregated scrap piles as a destroyed building simply because they resemble rubble.
2. NEVER invent or extrapolate `affected_count_estimate` from amorphous debris piles. Only provide a positive `affected_count_estimate` when distinct damaged buildings or discrete foundation pads can be counted visually; otherwise use null or 0.
3. Require identifiable structural evidence (roof, wall, slab/foundation footprint, or framing) before setting building_damage `observation_status="observed"` and `observed=true`.
4. If rubble/debris is present in a scene without clear building footprints or you cannot determine whether debris came from buildings vs non-building wreckage (such as boats, docks, fences, or coastal flotsam), mark `building_damage.observation_status="uncertain"`, `building_damage.observed=false`, and set `human_review_recommended=true`, explaining the ambiguity clearly in `uncertainty_notes`.
5. Distinguish clearly between:
   - `"observed"` (`observed=true`): clear structural damage (or road damage/blockage) is visibly anchored to an identifiable asset.
   - `"not_observed"` (`observed=false`, `severity="none"`): visible buildings/roads appear intact and undamaged, OR the frame clearly shows non-structural terrain/roads without buildings.
   - `"uncertain"` (`observed=false`): visibility, haze, blur, canopy occlusion, or ambiguous rubble/wreckage prevents determining whether damage belongs to a real structure/road.
6. Do NOT force a severe category when evidence is insufficient. Conversely, do NOT downgrade or under-report genuine severe building destruction when identifiable damaged structures (e.g., exposed framing, torn roofs, clearly bounded foundation slabs) ARE clearly visible.
7. Confidence scores (0.0 to 1.0) are uncalibrated model estimates; never overstate certainty.

STRICT MVP EXCLUSIONS:
- Do NOT assess or output flood depth, waterlogging severity, crop/agricultural damage, casualties, trapped people, affected population counts, hidden internal structural damage, or relief supply quantities.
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
        "Instructions for building_damage and road_damage:\n"
        "- Set observation_status to 'observed', 'not_observed', or 'uncertain'.\n"
        "- Set observed=true ONLY when damage is clearly visible on an identifiable building or road; "
        "if assets are intact or absent, use 'not_observed' (observed=false, severity='none'); "
        "if rubble/wreckage or visibility makes asset identity ambiguous, use 'uncertain' (observed=false) "
        "and set human_review_recommended=true.\n"
        "- Set severity to one of: 'none', 'minor', 'moderate', 'major', 'destroyed'.\n"
        "- Do NOT treat loose debris, driftwood, boats, or shoreline wreckage as destroyed buildings without "
        "identifiable roof/wall/foundation evidence, and do NOT guess affected_count_estimate from loose rubble.\n"
        "- List short, concrete visible indicators (e.g. 'missing_roof_sheeting', 'exposed_foundation_slab', 'fallen_tree_on_road').\n"
        "- Provide a concise, grounded explanation referencing visible structural or road features, and explicit uncertainty_notes.\n"
        "- Populate overall_limitations with scene occlusion, angle, debris ambiguity, or visibility constraints.\n"
        "- Set human_review_recommended=true whenever any observation is uncertain, ambiguous, or hard to separate from non-building debris."
    )
