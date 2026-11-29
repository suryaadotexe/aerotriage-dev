"""Human Verification Centre for reviewing flagged, uncertain, unusable, and conflicting items."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ai.assessment_pipeline import submit_human_verification
from config import AppConfig
from schemas import DamageSeverityLevel, DataOrigin, VerificationStatus
from ui.components import (
    render_original_download_button,
    render_provenance_badge,
    render_quality_badge,
    render_safe_media_image,
    render_severity_badge,
    render_simulated_data_warning,
)
from ui.navigation import navigate_to
from ui.services import FlaggedAssessmentItem, collect_flagged_items

_OVERRIDE_CHOICES: list[str] = [
    "No override (keep AI)",
    DamageSeverityLevel.NONE.value,
    DamageSeverityLevel.MINOR.value,
    DamageSeverityLevel.MODERATE.value,
    DamageSeverityLevel.MAJOR.value,
    DamageSeverityLevel.DESTROYED.value,
]


def _parse_override(choice: str) -> DamageSeverityLevel | None:
    if choice == "No override (keep AI)":
        return None
    return DamageSeverityLevel(choice)


def render_verification_page(
    *,
    config: AppConfig,
    db_path: Path,
    include_simulated: bool,
) -> None:
    """Render the Flagged Images & Human Verification Centre."""
    st.title("Human Verification Centre")
    st.caption(
        "Review uncertain, unusable, failed, or conflicting assessments. "
        "Human decisions require an explicit reviewer name and preserve original AI findings."
    )

    flagged = collect_flagged_items(
        db_path=db_path, config=config, include_simulated=include_simulated
    )
    if not flagged:
        st.info("No flagged images or verification items found.")
        return

    if any(item.location.origin == DataOrigin.SIMULATED for item in flagged):
        render_simulated_data_warning(
            "Simulated flagged items are included for demonstration and clearly marked."
        )

    f1, f2 = st.columns(2)
    loc_options = ["All locations"] + sorted(
        {item.location.location_code for item in flagged}
    )
    chosen_loc = f1.selectbox("Filter by location", options=loc_options, key="ver_loc_filter")
    status_filter = f2.selectbox(
        "Filter by review state",
        options=[
            "All flagged items",
            "Pending review only",
            "Reviewed (approved/overridden/rejected)",
        ],
        key="ver_status_filter",
    )

    filtered: list[FlaggedAssessmentItem] = []
    for item in flagged:
        if chosen_loc != "All locations" and item.location.location_code != chosen_loc:
            continue
        if status_filter == "Pending review only" and (
            item.current_review_status != VerificationStatus.PENDING_REVIEW.value
        ):
            continue
        if status_filter == "Reviewed (approved/overridden/rejected)" and (
            item.current_review_status == VerificationStatus.PENDING_REVIEW.value
        ):
            continue
        filtered.append(item)

    st.caption(f"Showing {len(filtered)} flagged/reviewable assessment(s).")

    for idx, item in enumerate(filtered):
        ass = item.assessment
        loc = item.location
        media = item.media
        fname = media.original_filename if media is not None else ass.media_id

        with st.container(border=True):
            header_l, header_r = st.columns([3, 1])
            with header_l:
                st.markdown(
                    f"### {fname} — {loc.area_name} (`{loc.location_code}`)  \n"
                    + render_provenance_badge(loc.origin)
                    + render_quality_badge(ass.quality.status),
                    unsafe_allow_html=True,
                )
            with header_r:
                if st.button(
                    "Open Location Report",
                    key=f"ver_open_rep_{ass.assessment_id}_{idx}",
                    width="stretch",
                ):
                    navigate_to("Damage Reports", location_code=loc.location_code)
                    st.rerun()

            st.markdown(
                f"**Review status:** `{item.current_review_status}` | "
                f"**Flag reasons:** {', '.join(item.flag_reasons)}"
            )
            if ass.human_review_reasons:
                st.warning(
                    "**Provisional AI Review Triggers:** "
                    + " | ".join(ass.human_review_reasons)
                )
            issues_str = ", ".join(i.value for i in ass.quality.issues) or "none"
            st.caption(f"Quality issues: {issues_str} | Notes: {ass.quality.notes}")

            if ass.has_model_conflict:
                st.warning(f"Model conflict flagged: {ass.evidence_summary}")
            if ass.assessment_status == "failed":
                st.error(f"AI failure recorded: {ass.error_message}")
            if ass.assessment_skipped_reason:
                st.warning(f"Assessment skipped: {ass.assessment_skipped_reason}")

            left_col, right_col = st.columns([1, 1.3])
            with left_col:
                render_safe_media_image(
                    media, ass.quality.preserved_original_path, caption=fname
                )
                render_original_download_button(
                    media,
                    ass.quality.preserved_original_path,
                    key=f"ver_dl_{ass.assessment_id}_{idx}",
                )

            with right_col:
                st.markdown("**Stored AI Observations (Preserved)**")
                if ass.building_damage is not None:
                    st.markdown(
                        "Building: "
                        + render_severity_badge(level=ass.building_damage.severity)
                        + f" — {ass.building_damage.explanation}",
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption("Building: None recorded.")

                if ass.road_damage is not None:
                    st.markdown(
                        "Road: "
                        + render_severity_badge(level=ass.road_damage.severity)
                        + f" (blocked={ass.road_damage.blocked_or_impassable}) — "
                        + ass.road_damage.explanation,
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption("Road: None recorded.")

                if item.latest_verification is not None:
                    lv = item.latest_verification
                    st.info(
                        f"Latest verification (`{lv.status.value}`) by **{lv.reviewer_name}** "
                        f"at `{lv.reviewed_at.isoformat()}` | Notes: {lv.notes or '—'}"
                    )

                with st.form(key=f"ver_form_{ass.assessment_id}"):
                    reviewer_name = st.text_input(
                        "Reviewer Name *",
                        value="",
                        placeholder="Enter reviewer name (required)",
                        key=f"ver_reviewer_{ass.assessment_id}",
                    )
                    decision = st.selectbox(
                        "Verification Decision",
                        options=[
                            VerificationStatus.APPROVED.value,
                            VerificationStatus.OVERRIDDEN.value,
                            VerificationStatus.REJECTED_UNUSABLE.value,
                            VerificationStatus.PENDING_REVIEW.value,
                        ],
                        key=f"ver_decision_{ass.assessment_id}",
                    )
                    b_ovr = st.selectbox(
                        "Building Severity Override",
                        options=_OVERRIDE_CHOICES,
                        key=f"ver_b_ovr_{ass.assessment_id}",
                    )
                    r_ovr = st.selectbox(
                        "Road Severity Override",
                        options=_OVERRIDE_CHOICES,
                        key=f"ver_r_ovr_{ass.assessment_id}",
                    )
                    notes = st.text_area(
                        "Verification Notes",
                        value="",
                        key=f"ver_notes_{ass.assessment_id}",
                    )
                    submitted = st.form_submit_button("Submit Verification Decision")

                if submitted:
                    clean_reviewer = reviewer_name.strip()
                    chosen_status = VerificationStatus(decision)
                    if not clean_reviewer:
                        st.error(
                            "Explicit reviewer name is required; reviewer identity cannot be blank."
                        )
                    elif (
                        chosen_status == VerificationStatus.REJECTED_UNUSABLE
                        and not notes.strip()
                    ):
                        st.error(
                            "Please enter a rejection reason in Verification Notes when rejecting an assessment."
                        )
                    else:
                        saved_ver, score_res = submit_human_verification(
                            assessment_id=ass.assessment_id,
                            status=chosen_status,
                            reviewer_name=clean_reviewer,
                            building_severity_override=_parse_override(b_ovr),
                            road_severity_override=_parse_override(r_ovr),
                            notes=notes.strip(),
                            db_path=db_path,
                            config=config,
                            rescore_location=(
                                chosen_status != VerificationStatus.PENDING_REVIEW
                            ),
                        )
                        msg = (
                            f"Saved verification `{saved_ver.verification_id}` "
                            f"(`{saved_ver.status.value}`) by {saved_ver.reviewer_name}."
                        )
                        if score_res is not None:
                            msg += (
                                f" New historical scoring snapshot created "
                                f"(combined severity={score_res.severity.combined_damage_severity}, "
                                f"priority={score_res.relief_priority.priority_score})."
                            )
                        st.success(msg)
