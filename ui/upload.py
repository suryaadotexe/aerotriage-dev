"""Mode 1: Feed Images for a Report — primary controlled upload & AI assessment workflow."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ai.assessment_pipeline import assess_media
from config import AppConfig
from db.database import (
    get_location,
    list_assessments_for_location,
    list_locations,
    list_media_for_location,
    save_location,
)
from mapping.street_view import is_valid_lat_lon
from schemas import DataOrigin, GeoCoordinate, LocationRecord, QualityStatus
from ui.components import (
    render_priority_badge,
    render_severity_badge,
)
from ui.navigation import navigate_to
from ui.services import (
    BatchProcessingItemStatus,
    compute_upload_batch_signature,
    process_uploaded_files_for_location,
)


def render_upload_page(*, config: AppConfig, db_path: Path) -> None:
    """Render the primary user-controlled media upload and assessment workflow."""
    st.title("Feed Images for a Report")
    st.caption(
        "Primary MVP workflow: select or create an uploaded location, upload aerial images "
        "or supported videos, run quality safeguards, and submit for building & road damage assessment."
    )

    if not (config.has_gemini_api_key and config.has_gemini_model):
        st.warning(
            "Gemini API credentials or `GEMINI_MODEL` are not configured. "
            "Quality checks and original-file preservation will still run, while AI inference "
            "will record a clear configuration failure rather than fabricating zero damage. "
            "Configure `GEMINI_API_KEY` and `GEMINI_MODEL` in `.env`."
        )
    if not config.is_roboflow_enabled:
        st.info(
            "Roboflow detection is currently disabled (optional; unconfigured or unverified classes). "
            "Assessments will run in Gemini-only mode without fabricated bounding boxes."
        )

    uploaded_locations = list_locations(db_path, origin=DataOrigin.UPLOADED, config=config)

    st.subheader("1. Location Selection or Entry")
    mode_options = (
        ["Select existing uploaded location", "Create new uploaded location"]
        if uploaded_locations
        else ["Create new uploaded location"]
    )
    loc_mode = st.radio(
        "Location input mode",
        options=mode_options,
        horizontal=True,
        key="upload_loc_mode",
    )

    selected_location_code: str | None = None
    if loc_mode == "Select existing uploaded location" and uploaded_locations:
        loc_map = {
            f"{loc.location_code} — {loc.area_name} ({loc.district})": loc
            for loc in uploaded_locations
        }
        chosen_label = st.selectbox(
            "Existing uploaded locations (simulated demo locations excluded)",
            options=list(loc_map.keys()),
            key="upload_existing_loc_select",
        )
        chosen_loc = loc_map[chosen_label]
        selected_location_code = chosen_loc.location_code
        if chosen_loc.coordinates is not None:
            st.caption(
                f"Coordinates: {chosen_loc.coordinates.latitude:.5f}, "
                f"{chosen_loc.coordinates.longitude:.5f} (source: {chosen_loc.coordinates.source})"
            )
        else:
            st.info(
                "Coordinates absent for this location — reports and comparisons work normally, "
                "and it will appear in the non-map location list without fabricated map markers."
            )
    else:
        include_coords = st.checkbox(
            "Provide verified / user-supplied GPS coordinates (optional)",
            value=False,
            key="upload_include_coords",
        )
        st.caption(
            "Coordinates must be supplied by the operator or verified EXIF — never guessed or inferred from area name."
        )
        with st.form("create_uploaded_location_form"):
            c1, c2, c3 = st.columns(3)
            new_code = c1.text_input("Location Code *", placeholder="e.g. ODI-PURI-WARD-01")
            new_area = c2.text_input("Affected Area Name *", placeholder="e.g. Puri Ward 4 Cluster")
            new_district = c3.text_input("District *", placeholder="e.g. Puri")

            lat_col, lon_col = st.columns(2)
            lat_val = lat_col.number_input(
                "Latitude (-90 to 90)",
                min_value=-90.0,
                max_value=90.0,
                value=19.8135,
                format="%.6f",
                disabled=not include_coords,
            )
            lon_val = lon_col.number_input(
                "Longitude (-180 to 180)",
                min_value=-180.0,
                max_value=180.0,
                value=85.8312,
                format="%.6f",
                disabled=not include_coords,
            )

            create_submitted = st.form_submit_button("Create Uploaded Location")

        if create_submitted:
            clean_code = new_code.strip()
            clean_area = new_area.strip()
            clean_dist = new_district.strip()
            if not clean_code or not clean_area or not clean_dist:
                st.error("Location Code, Affected Area Name, and District are required.")
            else:
                existing = get_location(clean_code, db_path, config=config)
                if existing is not None:
                    if existing.origin == DataOrigin.SIMULATED:
                        st.error(
                            f"Location code '{clean_code}' belongs to a simulated demo record; "
                            "new uploads cannot be attached to simulated locations."
                        )
                    else:
                        st.warning(
                            f"Location '{clean_code}' already exists; select it from existing locations."
                        )
                        selected_location_code = clean_code
                else:
                    coords: GeoCoordinate | None = None
                    if include_coords:
                        if not is_valid_lat_lon(lat_val, lon_val):
                            st.error("Supplied coordinates are invalid.")
                        else:
                            coords = GeoCoordinate(
                                latitude=float(lat_val),
                                longitude=float(lon_val),
                                source="user_supplied",
                            )
                    if not include_coords or coords is not None:
                        created = LocationRecord(
                            location_code=clean_code,
                            area_name=clean_area,
                            district=clean_dist,
                            coordinates=coords,
                            origin=DataOrigin.UPLOADED,
                        )
                        save_location(created, db_path, config=config)
                        st.success(f"Created uploaded location '{clean_code}'.")
                        selected_location_code = clean_code
                        st.session_state["upload_active_location"] = clean_code

        if selected_location_code is None:
            remembered = st.session_state.get("upload_active_location")
            if remembered and get_location(remembered, db_path, config=config) is not None:
                selected_location_code = remembered

    st.divider()
    st.subheader("2. Media Upload (Images & Supported Videos)")
    if not selected_location_code:
        st.info("Select or create an uploaded location above before uploading media.")
        return

    st.session_state["upload_active_location"] = selected_location_code
    capture_phase = st.selectbox(
        "Capture phase for this upload batch",
        options=["after", "before"],
        index=0,
        key="upload_capture_phase",
    )

    allowed_types = [
        "jpg",
        "jpeg",
        "png",
        "webp",
        *[ext.lstrip(".") for ext in config.video.supported_video_extensions],
    ]
    uploaded = st.file_uploader(
        "Select one or more aerial images or videos",
        type=allowed_types,
        accept_multiple_files=True,
        key="upload_media_files",
    )

    if uploaded:
        video_exts = {ext.lower() for ext in config.video.supported_video_extensions}
        st.markdown("**Selected Files Preview**")
        preview_rows = []
        file_tuples: list[tuple[str, bytes]] = []
        for f in uploaded:
            payload = f.getvalue()
            ext = Path(f.name).suffix.lower()
            kind = "video" if ext in video_exts else "image"
            preview_rows.append(
                {
                    "Filename": f.name,
                    "Media Type": kind,
                    "Size (KB)": round(len(payload) / 1024.0, 1),
                }
            )
            file_tuples.append((f.name, payload))
        st.table(preview_rows)

        batch_sig = compute_upload_batch_signature(selected_location_code, file_tuples)
        already_processed = (
            st.session_state.get("last_processed_batch_sig") == batch_sig
        )

        if already_processed:
            st.info(
                "This exact batch has already been ingested and assessed. "
                "Upload different files or inspect existing media below to avoid duplicate processing on reruns."
            )

        if st.button(
            "Run Quality Check & AI Assessment",
            type="primary",
            disabled=already_processed,
            key="btn_run_upload_assessment",
        ):
            with st.spinner("Ingesting media, checking image quality, and running assessment..."):
                results = process_uploaded_files_for_location(
                    location_code=selected_location_code,
                    uploaded_files=file_tuples,
                    capture_phase=capture_phase,
                    config=config,
                    db_path=db_path,
                )
            st.session_state["last_processed_batch_sig"] = batch_sig
            st.session_state["last_batch_results"] = results

    last_results: list[BatchProcessingItemStatus] = st.session_state.get(
        "last_batch_results", []
    )
    if last_results:
        st.subheader("3. Processing Status")
        for item in last_results:
            with st.container(border=True):
                st.markdown(
                    f"**{item.filename}** (`{item.media_kind}`) — **{item.status_label}**"
                )
                st.caption(item.detail)

    st.divider()
    st.subheader(f"4. Persisted Location Summary (`{selected_location_code}`)")
    from db.database import get_location_report

    report = get_location_report(selected_location_code, db_path, config=config)
    media_list = list_media_for_location(selected_location_code, db_path, config=config)
    assessments = list_assessments_for_location(selected_location_code, db_path, config=config)

    if report is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Media Records", len(media_list))
        c2.metric("Assessments", len(assessments))
        with c3:
            st.markdown(
                "**Combined Severity**  \n"
                + render_severity_badge(score=report.severity.combined_damage_severity),
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                "**Relief Priority (Heuristic)**  \n"
                + render_priority_badge(
                    report.relief_priority.priority_score,
                    report.relief_priority.priority_tier,
                ),
                unsafe_allow_html=True,
            )

        if st.button(
            "Open Detailed Location Report",
            key="upload_open_detail_btn",
        ):
            navigate_to("Damage Reports", location_code=selected_location_code)
            st.rerun()

    # Allow explicit re-assessment of existing images without automatic rerun triggers
    image_media = [m for m in media_list if m.media_type in {"image", "video_frame"}]
    if image_media:
        with st.expander("Inspect or Explicitly Re-assess Existing Media"):
            media_options = {
                f"{m.original_filename} ({m.media_id})": m for m in image_media
            }
            chosen_m_key = st.selectbox(
                "Select persisted image or extracted frame",
                options=list(media_options.keys()),
                key="upload_reassess_select",
            )
            chosen_media = media_options[chosen_m_key]
            existing_for_media = [
                a for a in assessments if a.media_id == chosen_media.media_id
            ]
            if existing_for_media:
                latest_a = existing_for_media[-1]
                st.caption(
                    f"Latest assessment `{latest_a.assessment_id}`: status={latest_a.assessment_status}, "
                    f"quality={latest_a.quality.status.value}, review_required={latest_a.human_review_required}"
                )
            if st.button(
                "Explicitly Re-run AI Assessment for Selected Media",
                key="btn_explicit_reassess",
            ):
                rerun_res = assess_media(
                    chosen_media.media_id,
                    db_path=db_path,
                    config=config,
                    run_scoring=True,
                )
                if rerun_res.assessment.quality.status == QualityStatus.UNUSABLE:
                    st.warning(
                        f"Skipped AI: {rerun_res.assessment.assessment_skipped_reason}"
                    )
                elif rerun_res.assessment.assessment_status == "failed":
                    st.error(
                        f"Assessment failed: {rerun_res.assessment.error_message}"
                    )
                else:
                    st.success(
                        f"New assessment `{rerun_res.assessment.assessment_id}` saved."
                    )
