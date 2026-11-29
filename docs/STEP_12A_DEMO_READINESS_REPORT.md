# AeroTriage Odisha — Step 12A Hackathon Demo Readiness Audit Report

**Audit Date:** 2026-11-29  
**Target Checkpoint:** Branch `main` @ Commit `f1c9a704856336fa050d8e7bd07e2d8f531df378`  
**Audit Scope:** Code, Git hygiene, end-to-end demo workflow, API/offline failure safeguards, five-minute stage script, technical accuracy, and offline verification suite (`pytest`). No new features were added, no architecture was altered, and no Git commits/pushes were performed.

---

## 1. Audit Summary

AeroTriage Odisha is architecturally complete for its MVP scope (**post-cyclone building damage and road damage only**, excluding flood, crop/agriculture, and unimplemented Mode 2 live feeds). All seven Streamlit pages, SQLite persistence, Pillow/OpenCV image-quality gating, Gemini (`gemini-3.5-flash`) structured output validation, Step 10 false-positive structural safeguards, human verification overrides/rejections, separated damage severity vs. prototype relief priority scoring, and Folium mapping are operational and pass **`99 passed, 4 deselected`** in the offline test suite.

However, **two pre-demo operational conditions** prevent an unconditional `READY` status without preparation:

1. **Free Tier Gemini API Quota Exhausted During Step 11 (`HTTP 429`):** At 2026-11-29 10:03 IST, the configured `.env` Free Tier key exhausted its daily request quota (`20` requests/day, `GenerateRequestsPerDayPerProjectPerModel-FreeTier`, retry delay ~3h26m). Live upload inference of new analysable images on stage will fail safely unless quota has reset or a higher-tier key is configured prior to presenting.
2. **Default Runtime Database (`data/aerotriage.db`) Currently Empty (`0` Locations):** Out of the box, `data/aerotriage.db` contains `0` locations and `data/uploads/` contains only `.gitkeep`. To demonstrate genuine pre-assessed RescueNet aerial imagery alongside Odisha map markers without burning live API quota on stage, the presenter should launch Streamlit against a pre-seeded backup database (`step11_pilot_ui.db` or a dedicated demo DB prepared in Step 12B) rather than starting from an empty database.

**Final Readiness Verdict:** **`READY WITH CONDITIONS`**

---

## 2. Git and Project Status

| Check | Verified State | Notes |
| :--- | :--- | :--- |
| **Branch & Commit** | `main` @ `f1c9a704856336fa050d8e7bd07e2d8f531df378` | Commit message: `fix(mvp): prevent duplicate unusable assessments, fix Streamlit light theme & GPS form toggle, and add pilot demo docs` |
| **Working Tree Before Report** | Clean | `nothing to commit, working tree clean`; `.streamlit/config.toml` and `docs/PILOT_DEMO.md` tracked cleanly in `f1c9a70` |
| **Dependencies (`pyproject.toml`)** | Complete | Python `>=3.12,<3.13`; includes `streamlit`, `folium`, `streamlit-folium`, `google-genai`, `inference-sdk`, `opencv-python-headless`, `pillow`, `pydantic`, `pandas`, `python-dotenv`, `pytest` (`uv` excludes `opencv-python`) |
| **Config & Secrets** | Safe | `.env` exists locally (`has_gemini_api_key=True`, `GEMINI_MODEL=gemini-3.5-flash`, `is_roboflow_enabled=False`); `.env` is ignored by `.gitignore` line 16; `.env.example` holds placeholder tokens only |
| **Documentation Consistency** | Verified | `README.md`, `docs/PILOT_DEMO.md`, `.streamlit/config.toml`, `data/real_test/ATTRIBUTION.md`, and `data/real_test/manifest.json` align on `gemini-3.5-flash`, optional Roboflow gating, and `CC BY-NC-ND 4.0` exclusions |
| **Dataset & DB Exclusions** | Clean | `data/real_test/images/` (10 RescueNet JPEGs present locally), `data/real_test/masks/`, `RescueNet-classification-test.csv`, `RescueNet-Segmentation-Dataset-Note.txt`, and `*.db` (`data/aerotriage.db`) are all ignored via `.gitignore` |
| **All 7 Streamlit Pages (`app.py`)** | Present & Verified | `Overview`, `Feed Images for a Report`, `Location Comparison`, `Damage Reports`, `Human Verification Centre`, `Geographic Map`, `Live Disaster Reports — Coming Soon` |

**Minor Non-Blocking Observation:** `data/aerotriage.db` (`159,744` bytes) has initialized tables with `0` locations, so starting `streamlit run app.py` with default `.env` paths starts in an empty state until the presenter clicks **Seed Simulated Odisha Sample Data** or points `AEROTRIAGE_DB_PATH` + `AEROTRIAGE_UPLOADS_DIR` to a pre-populated demo dataset.

---

## 3. Demonstration Workflow Audit Results

| Workflow Step | Status | Evidence & Notes |
| :--- | :--- | :--- |
| 1. Start Streamlit app (`app.py`) | **PASS** | Starts cleanly (`Streamlit 1.67.0`), `.streamlit/config.toml` (`base = "light"`) + `ui/styles.py` provide crisp contrast across main canvas and dark sidebar |
| 2. Open **Overview** | **PASS** | Cleanly separates `Uploaded Operational Records` vs. `Simulated Odisha Demonstration Records (Demo Only)` with `SIMULATED DEMONSTRATION DATA PRESENT` banner |
| 3. Navigate to **Feed Images for a Report** | **PASS** | Radio switch cleanly selects existing uploaded location or creates a new location with optional user-supplied GPS toggle (`upload_include_coords`) |
| 4. Select aerial image & 5. Enter location name | **PASS** | 10 genuine RescueNet JPEGs available locally (`data/real_test/images/`); creating new locations rejects simulated ID collisions |
| 6. Upload & process image | **CONDITIONAL** | Ingestion, original-file preservation (`SHA-256`), and quality gates run locally with **0 API quota**. Uploading *blurred/unusable* captures works 100% offline. Uploading *new analysable/uncertain* images requires live Gemini API quota (currently hit `429` on Free Tier; pre-persisted live results exist in Step 10/11 validation DBs) |
| 7. Display AI assessment | **PASS** | Displays `gemini-3.5-flash` structured JSON results, quality badge, evidence summary, and limitations |
| 8. Show building & road damage separately | **PASS** | Separate `Building Damage Observation` and `Road Damage Observation` sections (`observation_status`, `severity`, `blocked_or_impassable`, uncalibrated `confidence`, indicators, explanation) |
| 9. Explain image quality & uncertainty handling | **PASS** | Quality issues (`low_resolution`, `blurry`, `poor_lighting`, `high_haze`, `heavy_obstruction`), `uncertain` review flags, and pre-AI `unusable` cutoff visible in Reports and Verification Centre |
| 10. Show severity & relief priority separately | **PASS** | `Physical Damage Severity` (`building`, `road`, `combined`) displayed side-by-side with `Relief Priority` (`priority_score`, `priority_tier`, `is_scientifically_validated=False` alert box, `ScoreExplanation` expanders) |
| 11. Open **Damage Reports** & original image | **PASS** | Renders preserved uploaded JPEGs, before/after pairs when present, bounding-box overlays when real detections exist, and `Download Preserved Original` button; simulated placeholder records show explicit file-absent notice cleanly |
| 12. Demonstrate **Human Verification Centre** | **PASS** | Enforces non-blank reviewer name and mandatory rejection notes; preserves original AI outputs during `approved`, `overridden` (separate building/road overrides), and `rejected_unusable`; updates downstream comparison & report views cleanly |
| 13. Open **Location Comparison** | **PASS** | Displays `SIMULATED DEMO` vs `UPLOADED` provenance, separated domain scores, `Not available` / `Insufficient evidence` for unreviewed/rejected records (never `0`), sorting, and one-click report opening |
| 14. Open **Geographic Map** | **PASS** | Renders Odisha map centered on `(20.45°N, 85.10°E)` with separate Severity / Priority / Simulated layers and explicit warning banner (`SIMULATED LOCATIONS SHOWN — NOT REAL DISASTER INCIDENTS`) |
| 15. Distinguish uploaded RescueNet vs simulated Odisha data | **PASS** | RescueNet records (`coords=None`) appear in **Locations Excluded from Map (Missing or Invalid Coordinates)** without fabricated GPS, while `ODI-SIM-PURI-01`..`03` carry `source="simulated_sample"` |

**Fresh Gemini API Call Needed Now?** **No.** Re-using existing persisted live assessments (from `step11_pilot_ui.db` / `step10_live.db`) alongside offline simulated seeding and an unusable-image pre-AI upload allows a complete verification/demo without consuming or failing on Free Tier quota.

---

## 4. Failure Modes, Connectivity Risks & Safeguard Verification

| Scenario | Actual Verified Code Behaviour | Damage Fabrication Risk |
| :--- | :--- | :--- |
| **Gemini HTTP `429 RESOURCE_EXHAUSTED`** | `_classify_api_error()` maps to `GeminiRateLimitError`, retries up to `GEMINI_MAX_RETRIES` (default `2`) with exponential backoff, then `assess_media()` persists `assessment_status="failed"`, sanitized `error_message`, `human_review_required=True`, and skips scoring. | **Zero** (`building_damage=None`, `road_damage=None`, `priority_tier="insufficient_data"`) |
| **Gemini HTTP `503` / `504` / Timeout** | `HTTP 408`/`504` and socket timeouts map to `GeminiTimeoutError`; `HTTP >= 500` maps to `GeminiAPIError` (`retryable=True`). After bounded retries, fails cleanly with `assessment_status="failed"` and `human_review_required=True`. | **Zero** (`building_damage=None`, `road_damage=None`) |
| **No Internet Connectivity** | `assess_image()` catches `(ConnectionError, OSError)` → retry → clean `GeminiAPIError` failure persisted as `assessment_status="failed"`. Geographic Map renders markers, popups, legend overlay, and excluded-location list over neutral canvas even when OpenStreetMap tiles fail to load (`offline_fallback_enabled=True`). | **Zero** |
| **Blurry Uploaded Image** | `assess_image_quality()` flags `QualityStatus.UNUSABLE` when Laplacian blur variance `< 30.0` (or `UNCERTAIN` `< 80.0`). `unusable` images stop **before** Gemini and reuse a single `skipped_unusable` placeholder (`human_review_required=True`, `severity=None`). | **Zero** (enforced by Pydantic `enforce_unusable_image_safeguard`) |
| **Obstructed / Uncertain Image** | High haze (`> 0.85` unusable / `> 0.65` uncertain) or flat-tile obstruction (`> 0.60` unusable / `> 0.35` uncertain) or Step 10 structural disaggregation triggers set `human_review_required=True` and withhold automated severity/priority scoring until human review. | **Zero** (provisional only; excluded from numeric scores) |
| **Missing GPS Coordinates** | Allowed cleanly (`LocationRecord.coordinates = None`). Never inferred from location name. Listed under **Locations Excluded from Map (Missing or Invalid Coordinates)**; reports and comparisons operate normally. | **Zero** |
| **Unprocessable Video File** | `_validate_video_input()` / OpenCV decode failure raises `VideoProcessingError` cleanly releasing `VideoCapture` and recording `status_label="Ingestion / Video failed"` (`is_error=True`) in `ui/services.py` without crashing batch or fabricating frames. | **Zero** |
| **Application Restart** | SQLite (`PRAGMA foreign_keys=ON`, UTC ISO timestamps) persists locations, `media_records.preserved_original_path`, assessments, historical severity/priority snapshots, and review history across restarts; `init_database()` is idempotent. | **Zero** |
| **Reviewer Rejects AI Assessment** | `HumanVerificationCentre` requires non-empty reviewer name and non-empty rejection notes (`rejected_unusable`). Recalculation excludes rejected media from `evidence_groups` (`combined_damage_severity=None`, `priority_tier="insufficient_data"`), preserving original AI observations & file path. | **Zero** (never substitutes zero damage) |

---

## 5. Safe Backup Demonstration Plan (Zero Live API Quota Required)

If venue internet is unstable or Gemini Free Tier `429` quota is unavailable at presentation time:

1. **Before going on stage (`env`-isolated backup database):**
   Launch Streamlit pointed at a verified persisted validation database (e.g. a copy of `step11_pilot_ui.db` created in Step 12B with matching `uploads/` directory) so all **10 live `gemini-3.5-flash` RescueNet scenes + 4 `SIMULATED` Odisha records + preserved JPEG previews + human override (`RN-S10-11117`) + rejection (`RN-S10-11616`) + pending items (`RN-S10-11272`)** load instantaneously offline.
2. **Offline Safe Live Upload Trick (Zero API Calls):**
   During Page 2 (`Feed Images for a Report`), upload one severely blurred or dark test image (`Laplacian variance < 30.0` or brightness `< 20.0`). Because `assess_image_quality()` classifies it as `unusable`, the pipeline executes ingestion, SHA-256 preservation, quality analysis, and pre-AI cutoff **live on stage with zero Gemini network calls**, visually proving anti-fabrication without touching quota.
3. **Pure Offline Simulated Fallback (Fresh Clone):**
   If no RescueNet files or backup DB are present, click **Seed Simulated Odisha Sample Data** in the sidebar to populate `ODI-SIM-PURI-01`..`04` cleanly across all pages, explicitly stating all sample coordinates and assessments are simulated (`SIMULATED DEMO DATA`).

---

## 6. Five-Minute Hackathon Demonstration Script

| Segment | Time | Page | Exact Action | What Appears | Presenter Talking Points & Key Technical Takeaway for Judges |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Problem & Data Integrity** | `0:00 – 0:45` | **Overview** | Point to sidebar status & top metrics (`Uploaded Operational Records` vs. `Simulated Odisha Demonstration Records`). | Amber `SIMULATED DEMONSTRATION DATA PRESENT` banner; strictly separated KPI rows. | *Explain:* Post-cyclone triage focuses strictly on **buildings and roads** (no flood/crop bloat). Real uploaded evidence and Odisha demo placeholders **never** mix in dashboard totals. |
| **2. Quality Gate & Ingestion** | `0:45 – 1:45` | **Feed Images for a Report** | Select or create an uploaded location; show GPS toggle (`upload_include_coords`); upload a pre-blurred capture *(or live clear RescueNet image if quota confirmed)* and click process *(note duplicate-batch guard)*. | Blurry capture stopped pre-AI with a single `skipped_unusable` row (`Laplacian variance < 30.0`); clear scenes show building + road results. | *Key Takeaway:* Garbage imagery is **never sent to the LLM** and **never recorded as zero damage**; original UAV bytes (including DJI `MPO`-backed JPEGs) are preserved unmodified with SHA-256 integrity. |
| **3. False-Positive Guard & Human Override** | `1:45 – 3:00` | **Human Verification Centre** | Show `Pending review only` filter (`RN-S10-11272`, `RN-S10-11616`), or inspect `RN-S10-11117` (`overridden`). Fill reviewer name + override/reject form *(or show saved override/rejection states)*. | Ambiguous rubble (`11117.jpg`) flagged despite AI confidence; `overridden` decision updates building severity (`none`) while preserving original AI observation (`destroyed`). | *Key Takeaway:* Programmatic Step 10 structural-anchor safeguards catch shoreline debris false positives. Human reviewers must identify themselves, and **original AI findings stay auditably preserved** alongside overrides. |
| **4. Explainable Scoring & Comparison** | `3:00 – 4:00` | **Damage Reports** & **Location Comparison** | Open `RN-S10-11117` or `RN-S10-10838` in **Damage Reports**; expand `ScoreExplanation` breakdowns; switch to **Location Comparison**. | Separated `Physical Damage Severity` vs. `Relief Priority` (`is_scientifically_validated=False` alert); `Not available` / `Insufficient evidence` for rejected/unreviewed sites. | *Key Takeaway:* **Damage severity ≠ relief priority.** Road blockage weight (`0.25`) + building (`0.40`) + road severity (`0.25`) + reliability (`0.10`) are transparent, configurable prototype weights — explicitly marked **not scientifically validated**. |
| **5. Honest Map & Scope Discipline** | `4:00 – 5:00` | **Geographic Map** & **Coming Soon** | Pan Folium map showing `ODI-SIM-PURI-01`..`03`; scroll down to **Locations Excluded from Map**; click **Live Disaster Reports — Coming Soon**. | Coastal Odisha simulated markers (`dashed border` + simulated banner); 11 `coords=None` sites listed safely below map; Mode 2 clearly marked unimplemented. | *Key Takeaway:* **No fake GPS coordinates, no fake `(0,0)` markers, and no fake live drone streams.** Ready for verified field coordinates when deployed in Odisha. |

---

## 7. Technical Explanation Notes

- **Gemini 3.5 Flash Integration (`ai/gemini_client.py`):** Uses official `google-genai` SDK with `temperature=0.1`, structured JSON schema (`GeminiAssessmentPayload` with `extra="forbid"`), sanitized error handling (secrets redacted), MIME detection including DJI `MPO`-backed JPEG normalization, and bounded exponential-backoff retries (`429`, `408`, `504`, `>=500`; never retrying `401`/`403`/`404`).
- **Image-Quality Assessment (`processing/image_quality.py`):** Evaluates unmutated in-memory EXIF-transposed images across resolution (`< 256px` unusable / `< 512px` uncertain), Laplacian blur variance (`< 30` unusable / `< 80` uncertain), mean brightness, dynamic range/dark-channel haze (`> 0.85` unusable / `> 0.65` uncertain), and 4×4 tile flatness/occlusion (`> 0.60` unusable / `> 0.35` uncertain). `unusable` images skip AI cleanly.
- **Building & Road Damage Analysis (`ai/prompts.py`, `schemas.py`):** Enforces explicit `observation_status` (`observed`, `not_observed`, `uncertain`) separately for `building_damage` (roof/wall/foundation/framing collapse) and `road_damage` (washout, erosion, blockage via `blocked_or_impassable`), reporting uncalibrated confidences (`confidence_is_calibrated=False`).
- **False-Positive Safeguards (`ai/assessment_pipeline.py`):** Programmatic Step 10 checks (`_evaluate_semantic_review_triggers`) catch debris-only building claims lacking structural anchors, shoreline wreckage/disaggregation phrasing, unanchored `affected_count_estimate`, thin major/destroyed rationales, and severe occlusion — setting `human_review_required=True` and withholding automated scores regardless of LLM confidence.
- **Human Verification Workflow (`ui/verification.py`, `ai/assessment_pipeline.py`):** `submit_human_verification()` appends immutable `HumanVerificationRecord` entries requiring explicit `reviewer_name` (and non-blank `notes` on `rejected_unusable`), applies domain overrides strictly during scoring without overwriting original AI JSON/rows, and records a new timestamped scoring snapshot.
- **Severity Scoring (`scoring/severity.py`):** Maps ordinal grades (`none=0`, `minor=25`, `moderate=50`, `major=75`, `destroyed=100`) separately per domain across independent evidence units (collapsing frames from the same video so long clips do not double-count), excluding `unusable`/`rejected_unusable`/`failed` evidence, weighted `0.55` building + `0.45` road (`combined_damage_severity=None` when no evaluable evidence exists).
- **Relief Priority Scoring (`scoring/relief_priority.py`, `scoring/explanations.py`):** Separate configurable **experimental, non-scientifically validated heuristic** (`is_scientifically_validated=False`, explicit `PROTOTYPE_DISCLAIMER`) combining `0.40` building severity + `0.25` road severity + `0.25` road blockage disruption + `0.10` evidence reliability into tiers (`critical >= 75`, `high >= 50`, `medium >= 25`, `low < 25`, or `insufficient_data`).
- **Folium Geographic Visualisation (`mapping/map_builder.py`, `mapping/map_data.py`):** Validates finite WGS84 coordinates, omits `coordinates=None` locations cleanly into `excluded_locations`, separates `UPLOADED` vs. `SIMULATED` marker layers + Severity vs. Relief Priority layers, gates `HeatMap` aggregation behind a minimum of `5` scored plotted points, renders Google Maps Street View external URLs only from valid coordinates, and retains markers/legend offline when OpenStreetMap tiles fail.
- **SQLite Persistence (`db/database.py`):** Stores 10 transactional normalized tables (`PRAGMA foreign_keys=ON`), UTC ISO-8601 timestamps, provenance enforcement (`uploaded` vs. `simulated`), additive schema migrations, and filesystem references (`preserved_original_path`) rather than storing image binaries inside SQLite.
- **Roboflow Status & Limitations (`ai/roboflow_client.py`):** **Roboflow is completely optional and currently disabled (`Disabled`) by default.** It remains inactive unless `ROBOFLOW_API_KEY`, `ROBOFLOW_MODEL_ID`, AND an explicit `ROBOFLOW_VERIFIED_CLASSES` (`class_label:building|road`) mapping are configured. Unmapped or non-MVP detections are discarded, and generic object detectors are never treated as damage classifiers. When disabled or failing, Gemini-only assessment proceeds normally; when active and disagreeing with Gemini, `has_model_conflict=True` forces human review.

---

## 8. Known Limitations

1. **Free Tier Gemini API Limits:** Subject to 20 requests/day (`RESOURCE_EXHAUSTED` observed at 10:03 IST); high-volume live hackathon judging requires quota headroom, a billed tier, or pre-persisted backup records.
2. **Prototype Priority Weights Unvalidated:** All severity and relief-priority weights/thresholds (`0.40/0.25/0.25/0.10`, `75/50/25`, blur/haze thresholds) are configurable engineering assumptions and **not scientifically calibrated or officially endorsed disaster-response formulas**.
3. **Uncalibrated Model Confidences & Debris Ambiguity:** Gemini confidences (`0.0–1.0`) are uncalibrated; dense rubble or shoreline wreckage still benefits from human verification via Step 10 review gates.
4. **Empty Default Workspace DB & Simulated Placeholders:** `data/aerotriage.db` starts empty (`0` rows), and `ODI-SIM-*` simulated media point to non-existent demo paths (`data/simulated_samples/...`) showing explicit informational notices.
5. **Roboflow Disabled Without Damage-Trained Model:** Bounding-box overlays only appear when an external verified damage-detection Roboflow model is explicitly configured.
6. **External Dataset & Venue Tiles:** RescueNet (`CC BY-NC-ND 4.0`) scenes depict Florida UAV captures (`coordinates=None`) kept outside Git; OpenStreetMap tiles require internet or custom `AEROTRIAGE_MAP_TILE_URL`.

---

## 9. Final Readiness Verdict

**Verdict: `READY WITH CONDITIONS`**

All software architecture, safety guardrails, UI pages, and offline regression tests are verified and demo-ready. Full stage reliability requires satisfying two operational pre-flight conditions prior to presenting:
1. Launch against a pre-populated persisted SQLite demo DB (or seed simulated Odisha data if offline) so initial screens immediately showcase real evidence and map markers; and
2. Confirm Gemini API quota availability (or use an unusable-image pre-AI upload plus persisted live records as the zero-quota live demo path).
