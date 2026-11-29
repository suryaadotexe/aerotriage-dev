"""Detailed Location Damage Report page with separated severity, priority, and evidence."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import AppConfig
from schemas import DataOrigin, HumanVerificationRecord, QualityStatus, ScoreExplanation
from ui.components import (
    render_original_download_button,
    render_priority_badge,
    render_provenance_badge,
    render_quality_badge,
    render_safe_media_image,
    render_severity_badge,
    render_simulated_data_warning,
)
from ui.services import (
    find_before_after_pairs,
    load_location_summaries,
    render_detections_overlay,
)


def _render_score_explanation(expl: ScoreExplanation | None, title: str) -> None:
    if expl is None:
        return
    with st.expander(f"{title} — Explainable Breakdown"):
        st.markdown(f"**Summary:** {expl.plain_language_explanation}")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Component Values**")
            st.json(expl.component_values)
        with c2:
            st.markdown("**Normalised Weights**")
            st.json(expl.component_weights)
        with c3:
            st.markdown("**Weighted Contributions**")
            st.json(expl.weighted_contributions)

        e1, e2, e3 = st.columns(3)
        with e1:
            st.markdown("**Evidence Counts**")
            st.json(expl.evidence_counts)
        with e2:
            st.markdown("**Quality Counts**")
            st.json(expl.quality_counts)
        with e3:
            st.markdown("**Human Review Counts**")
            st.json(expl.human_review_counts)

        if expl.missing_or_excluded_evidence:
            st.markdown("**Missing or Excluded Evidence**")
            for note in expl.missing_or_excluded_evidence:
                st.markdown(f"- {note}")


def render_location_detail_page(
    *,
    config: AppConfig,
    db_path: Path,
    include_simulated: bool,
) -> None:
    """Render the detailed report for a selected Odisha location."""
    st.title("Detailed Location Damage Report")

    summaries = load_location_summaries(
        db_path=db_path, config=config, include_simulated=include_simulated
    )
    if not summaries:
        st.info("No locations are stored in the database yet.")
        return

    code_to_row = {row.location.location_code: row for row in summaries}
    codes = list(code_to_row.keys())
    preselected = st.session_state.get("selected_location_code")
    default_idx = codes.index(preselected) if preselected in codes else 0

    chosen_code = st.selectbox(
        "Select location",
        options=codes,
        index=default_idx,
        format_func=lambda c: (
            f"{code_to_row[c].location.area_name} ({c}) — "
            f"{'SIMULATED' if code_to_row[c].location.origin == DataOrigin.SIMULATED else 'UPLOADED'}"
        ),
        key="detail_location_select",
    )
    st.session_state["selected_location_code"] = chosen_code
    row = code_to_row[chosen_code]
    loc = row.location
    report = row.report
    sev = report.severity
    pri = report.relief_priority

    if loc.origin == DataOrigin.SIMULATED:
        render_simulated_data_warning(
            "This entire location report uses simulated sample data."
        )

    # 1. Location Metadata
    with st.container(border=True):
        st.markdown(
            f"### {loc.area_name} (`{loc.location_code}`)  \n"
            + render_provenance_badge(loc.origin),
            unsafe_allow_html=True,
        )
        m1, m2, m3 = st.columns(3)
        m1.markdown(f"**District:** {loc.district}")
        if loc.coordinates is not None:
            m2.markdown(
                f"**Coordinates:** {loc.coordinates.latitude:.5f}, {loc.coordinates.longitude:.5f}"
            )
            m3.markdown(f"**Coordinate Provenance:** `{loc.coordinates.source}`")
        else:
            m2.markdown("**Coordinates:** Not available")
            m3.markdown("**Coordinate Provenance:** Never inferred from area name")

    # 2. Evidence Summary
    st.subheader("Evidence & Review Summary")
    e1, e2, e3, e4, e5, e6 = st.columns(6)
    e1.metric("Images", row.image_count)
    e2.metric("Videos", row.video_count)
    e3.metric("Video Frames", row.video_frame_count)
    e4.metric("Analysable", sev.analysable_image_count)
    e5.metric("Uncertain", sev.uncertain_image_count)
    e6.metric("Unusable", sev.unusable_image_count)

    r1, r2, r3 = st.columns(3)
    r1.metric("Human Review Status", row.human_review_status)
    r2.metric("Pending Review Items", row.pending_review_count)
    r3.metric("Failed AI Assessments", row.failed_assessment_count)

    if row.pending_review_count > 0:
        st.warning(
            "**Provisional AI Findings — Human Verification Pending:** "
            f"{row.pending_review_count} assessment(s) require review and are excluded from automated "
            "location severity and relief-priority scoring until verified or overridden in the "
            "**Human Verification Centre**."
        )

    # 3. Separated Physical Damage Severity vs Prototype Relief Priority
    st.subheader("Damage Severity vs. Relief Priority")
    sev_col, pri_col = st.columns(2)
    with sev_col:
        with st.container(border=True):
            st.markdown("#### Physical Damage Severity (Analysable Imagery)")
            st.markdown(
                "**Building Damage Severity:** "
                + render_severity_badge(score=sev.building_severity_score),
                unsafe_allow_html=True,
            )
            st.markdown(
                "**Road Damage Severity:** "
                + render_severity_badge(score=sev.road_severity_score),
                unsafe_allow_html=True,
            )
            st.markdown(
                "**Combined Damage Severity:** "
                + render_severity_badge(score=sev.combined_damage_severity),
                unsafe_allow_html=True,
            )
            st.caption(sev.explanation)
            _render_score_explanation(sev.structured_explanation, "Severity Score")

    with pri_col:
        with st.container(border=True):
            st.markdown("#### Relief Priority (Prototype Decision-Support Heuristic)")
            st.markdown(
                render_priority_badge(pri.priority_score, pri.priority_tier),
                unsafe_allow_html=True,
            )
            st.caption(pri.explanation)
            st.warning(
                f"Validation status: `is_scientifically_validated={pri.is_scientifically_validated}` — "
                f"{pri.disclaimer}"
            )
            _render_score_explanation(pri.structured_explanation, "Relief Priority Score")

    # 4. Before-and-After Comparison
    st.subheader("Before-and-After Comparison")
    pairs = find_before_after_pairs(row.media_records, require_existing_files=True)
    if not pairs:
        st.info("No verified before-and-after image pair is available for this location.")
    else:
        if loc.origin == DataOrigin.SIMULATED:
            st.warning("Simulated before-and-after comparison pair (demo only).")
        for idx, (before_m, after_m) in enumerate(pairs, start=1):
            st.markdown(f"**Pair {idx}**")
            b_pane, a_pane = st.columns(2)
            with b_pane:
                st.caption(f"Before ({before_m.original_filename})")
                render_safe_media_image(before_m, before_m.preserved_original_path)
            with a_pane:
                st.caption(f"After ({after_m.original_filename})")
                render_safe_media_image(after_m, after_m.preserved_original_path)

    # 5. Per-Image Visual Evidence & Building/Road Breakdown
    st.subheader("Per-Image Assessments & Visual Evidence")
    if not report.image_assessments:
        st.info("No image assessments recorded for this location yet.")
        return

    media_map = {m.media_id: m for m in row.media_records}
    latest_ver: dict[str, HumanVerificationRecord] = {}
    for ver in sorted(
        row.verifications, key=lambda v: (v.reviewed_at, v.verification_id)
    ):
        latest_ver[ver.assessment_id] = ver

    for idx, ass in enumerate(report.image_assessments):
        media = media_map.get(ass.media_id)
        ver = latest_ver.get(ass.assessment_id)
        fname = media.original_filename if media else ass.media_id

        with st.container(border=True):
            st.markdown(
                f"**{fname}** (`{ass.media_id}`) — Assessment `{ass.assessment_id}`  \n"
                + render_quality_badge(ass.quality.status),
                unsafe_allow_html=True,
            )
            if media is not None and media.media_type == "video_frame":
                src_vid_name = (
                    Path(media.source_video_path).name
                    if media.source_video_path
                    else "source video"
                )
                ts_txt = (
                    f"{media.frame_timestamp_seconds:.2f}s"
                    if media.frame_timestamp_seconds is not None
                    else "timestamp unavailable"
                )
                st.caption(f"Extracted video frame from `{src_vid_name}` at `{ts_txt}`")

            issue_names = ", ".join(i.value for i in ass.quality.issues) or "none"
            st.caption(
                f"Quality issues: {issue_names} | Status: `{ass.assessment_status}` | "
                f"Human review required: `{ass.human_review_required}` | "
                f"Verification state: `{ver.status.value if ver is not None else ('pending_review' if ass.human_review_required else 'ai_unverified')}`"
            )
            if ass.human_review_reasons:
                st.warning(
                    "Review triggers: " + " | ".join(ass.human_review_reasons)
                )

            if ass.quality.status == QualityStatus.UNUSABLE:
                st.error(
                    f"Assessment withheld (unusable image): {ass.assessment_skipped_reason}"
                )
            elif ass.assessment_status == "failed":
                st.error(f"AI inference failed: {ass.error_message}")

            img_col, obs_col = st.columns([1, 1.3])
            with img_col:
                st.markdown("**Preserved Original Image**")
                shown = render_safe_media_image(
                    media, ass.quality.preserved_original_path, caption=fname
                )
                render_original_download_button(
                    media,
                    ass.quality.preserved_original_path,
                    key=f"dl_orig_{ass.assessment_id}_{idx}",
                )
                if ass.detections:
                    overlay = render_detections_overlay(
                        ass.quality.preserved_original_path, ass.detections
                    )
                    if overlay is not None:
                        st.markdown("**Detection Overlay (Roboflow)**")
                        st.image(
                            overlay,
                            caption=f"{len(ass.detections)} detection box(es)",
                            width="stretch",
                        )
                    else:
                        st.caption(
                            f"{len(ass.detections)} detection record(s) stored; image file unavailable for overlay."
                        )
                elif shown:
                    st.caption("No bounding-box evidence is available.")
                else:
                    st.caption("No bounding-box evidence is available.")

            with obs_col:
                st.markdown("**Building Damage Observation**")
                if ass.building_damage is None:
                    st.caption("No building damage observation recorded.")
                else:
                    bd = ass.building_damage
                    st.markdown(
                        render_severity_badge(level=bd.severity),
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"- Status: `{bd.observation_status or ('observed' if bd.observed else 'not_observed')}` | "
                        f"Confidence: `{bd.confidence:.2f}` *(uncalibrated model estimate)*"
                    )
                    if bd.indicators:
                        st.markdown(f"- Indicators: {', '.join(bd.indicators)}")
                    st.markdown(f"- Explanation: {bd.explanation}")
                    if bd.uncertainty_notes:
                        st.markdown(f"- Uncertainty: {bd.uncertainty_notes}")

                st.markdown("**Road Damage Observation**")
                if ass.road_damage is None:
                    st.caption("No road damage observation recorded.")
                else:
                    rd = ass.road_damage
                    st.markdown(
                        render_severity_badge(level=rd.severity),
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"- Status: `{rd.observation_status or ('observed' if rd.observed else 'not_observed')}` | "
                        f"Blocked/impassable: `{rd.blocked_or_impassable}` | "
                        f"Confidence: `{rd.confidence:.2f}` *(uncalibrated model estimate)*"
                    )
                    if rd.indicators:
                        st.markdown(f"- Indicators: {', '.join(rd.indicators)}")
                    st.markdown(f"- Explanation: {rd.explanation}")
                    if rd.uncertainty_notes:
                        st.markdown(f"- Uncertainty: {rd.uncertainty_notes}")

                if ass.limitations:
                    st.caption(f"Scene limitations: {ass.limitations}")
                if ass.evidence_summary:
                    st.caption(f"Evidence summary: {ass.evidence_summary}")

                if ver is not None:
                    st.info(
                        f"Human Verification (`{ver.status.value}`) by **{ver.reviewer_name}** "
                        f"at `{ver.reviewed_at.isoformat()}`  \n"
                        f"Building override: `{ver.building_severity_override.value if ver.building_severity_override else 'none'}` | "
                        f"Road override: `{ver.road_severity_override.value if ver.road_severity_override else 'none'}`  \n"
                        f"Notes: {ver.notes or '—'}"
                    )
