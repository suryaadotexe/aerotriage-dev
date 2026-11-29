# AeroTriage Odisha

AI-assisted post-cyclone disaster damage assessment and relief prioritisation platform focused on Odisha, India.

## MVP Scope

The current MVP focuses **exclusively** on:
1. **Building damage** assessment.
2. **Road damage** assessment.

Flood and agricultural/crop damage detection are explicitly excluded from this MVP.

## Operating Modes

- **Mode 1 — Feed Images for a Report (Primary MVP):** Upload aerial images (or supported videos for frame extraction), assign an affected area name or location code, run quality-gated AI assessment, and inspect structured reports, comparison tables, maps, and human verification workflows.
- **Mode 2 — Scan Live Reports (Future Extension):** Planned future integration with a real-time image/video database. No live feed or simulated external stream is fabricated.

## Setup (Python 3.12 + `uv`)

```bash
git clone <your-repo-url> aerotriage-odisha
cd aerotriage-odisha
uv python install 3.12
uv sync --dev
```

Copy `.env.example` to `.env` and set your own credentials locally (never commit `.env`):

```bash
cp .env.example .env
```

Windows PowerShell equivalent:

```powershell
Copy-Item .env.example .env
```

Environment variables:
- `GEMINI_API_KEY`: Required for live multimodal assessment (get a free key in Google AI Studio; keep private in `.env`).
- `GEMINI_MODEL`: Verified working default in `.env.example` is `gemini-3.5-flash` (configurable for other API-accessible Gemini models).
- `ROBOFLOW_API_KEY` *(optional)*: Leave blank to keep Roboflow disabled and run safely in Gemini-only mode.
- `ROBOFLOW_MODEL_ID` *(optional)*: Roboflow workspace/model ID.
- `ROBOFLOW_VERIFIED_CLASSES` *(optional)*: Explicit `label:building|road` mapping required before Roboflow detections are enabled.
- `AEROTRIAGE_DB_PATH` / `AEROTRIAGE_UPLOADS_DIR` / `AEROTRIAGE_FRAMES_DIR` *(optional)*: Override default local storage paths (`data/aerotriage.db` and `data/uploads`).

Quick start from a clean clone:
```bash
uv run pytest -v                 # Run offline test suite
uv run streamlit run app.py      # Auto-initialises SQLite DB and opens dashboard
```

## Database Architecture (SQLite)

Persistence is implemented in `db/database.py` using SQLite with `PRAGMA foreign_keys = ON`, parameterised queries, UTC ISO-8601 timestamps, transactional writes, and provenance checks (`uploaded` vs. `simulated`). Actual image binaries are **never** stored in SQLite; only file paths (`preserved_original_path`) and metadata are persisted.

### Tables

| Table | Purpose |
| --- | --- |
| `locations` | Affected Odisha area codes, names, districts, optional coordinates, and `origin` (`uploaded` / `simulated`). |
| `media_records` | Uploaded images, video files, and extracted frames linked to a location, preserving `preserved_original_path`. |
| `image_quality_assessments` | Pillow/OpenCV quality status (`analysable`, `uncertain`, `unusable`), issue flags, metrics, and human-review flag. |
| `image_assessments` | Per-image assessment headers linking media, quality evaluation, model identifier, skip reason, and timestamps. |
| `building_damage_observations` | Building-specific severity, confidence, affected-count estimate, indicators, and explanation. |
| `road_damage_observations` | Road-specific severity, confidence, passability/blockage flag, indicators, and explanation. |
| `bounding_box_detections` | Object-detection bounding boxes restricted to `building` and `road` domains. |
| `damage_severity_assessments` | Historical location-level building, road, and combined damage severity scores (with `combined_damage_severity = NULL` when no evaluable imagery exists). |
| `relief_priority_assessments` | Separate location-level relief priority scores/tiers with configurable unvalidated weights and disclaimer. |
| `human_verification_records` | Analyst review decisions (`pending_review`, `approved`, `overridden`, `rejected_unusable`) linked to the preserved original image path. |

### Initialise the Database & Seed Simulated Sample Data

```python
from data.sample_odisha import seed_simulated_sample_data
from db.database import init_database

init_database()  # Uses AEROTRIAGE_DB_PATH / default data/aerotriage.db from config.py
seed_simulated_sample_data()  # Safe & idempotent; never overwrites uploaded records
```

> **Simulated Data Notice:** All records created by `seed_simulated_sample_data()` in `data/sample_odisha.py` are **entirely simulated** for demonstration and testing (`origin="simulated"`, `coordinate_source="simulated_sample"`). They do not represent real cyclone incidents, real GPS coordinates, real drone captures, or verified disaster reports.

## OpenCV Dependency Decision

`inference-sdk==1.9.0` declares `opencv-python>=4.8.1.78,<=4.13.0`, which previously caused `uv` to install both `opencv-python==4.11.0.86` and `opencv-python-headless==5.1.0.95` into the same `cv2/` directory. To prevent conflicting OpenCV distributions while keeping server-side headless processing, `pyproject.toml` excludes `opencv-python` via `[tool.uv] exclude-dependencies = ["opencv-python"]` and pins `opencv-python-headless>=4.10.0,<=4.13.0` (locked at `4.11.0.86`, matching `inference-sdk`'s supported range). Note that `uv pip check` reports the metadata absence of the excluded `opencv-python` package name even though `opencv-python-headless==4.11.0.86` provides the compatible `cv2` runtime API.

## Image Quality Safeguards, Ingestion & Video Processing

Implemented in the `processing/` package (`processing/image_quality.py`, `processing/image_ingestion.py`, `processing/video_processing.py`).

### Quality Categories

- **`analysable`**: Provisional checks passed; suitable for AI-assisted building/road review.
- **`uncertain`**: Partial degradation detected (e.g., moderate blur, haze/low contrast, reduced resolution, suboptimal lighting, or partial featureless obstruction); **human review is required**.
- **`unusable`**: Severe degradation or unreadable/corrupted/empty media; **human review is required** and AI damage inference is withheld (`building_damage=None`, `road_damage=None`) with an explicit `assessment_skipped_reason`. Poor quality is never interpreted as zero damage.

### Provisional Metrics & Configurable Thresholds (`QualityThresholdsConfig` in `config.py`)

> **Disclaimer:** These thresholds are provisional engineering heuristics and are **not** scientifically validated. Passing quality checks does not guarantee suitability, and automated checks cannot detect every obstruction, haze condition, or unusable aerial image.

| Metric | Measurement | Provisional Uncertain Threshold | Provisional Unusable Threshold |
| --- | --- | --- | --- |
| Resolution | Decoded `width x height` (px) | `< 512x512` | `< 256x256` (or unreadable `0x0`) |
| Blur | Laplacian variance (`cv2.Laplacian`) | `< 80.0` | `< 30.0` |
| Brightness | Mean grayscale intensity (`0..255`) | `< 35.0` or `> 230.0` | `< 15.0` or `> 245.0` |
| Contrast | Grayscale intensity std dev | `< 22.0` | `< 8.0` |
| Haze indicator | Normalized dark-channel + dynamic-range score (`0..1`) | `> 0.65` | `> 0.85` |
| Obstruction heuristic | Fraction of 4x4 tiles that are featureless (`0..1`) | `>= 0.45` | `>= 0.75` |

### Image Ingestion & Original-File Preservation

- **Supported image formats:** `JPEG`, `PNG`, `WEBP` (verified by actual Pillow decoding rather than filename extensions alone).
- **Safeguards:** Enforces maximum byte size (`25 MiB` default), maximum dimensions (`12000x12000`, `80 MP` default), single-segment filename validation (rejecting path traversal), exclusive file creation (`"xb"`) with unique UUID suffixes, and `DataOrigin.UPLOADED` provenance.
- **Preservation:** Original files are stored unmodified in `uploads_dir`; any EXIF orientation normalization for quality analysis is performed only on an in-memory copy. Image binaries are never stored in SQLite.

### Video Frame Extraction

- Validates size (`200 MiB` default), duration (`600s` default), supported extensions (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`), and decodable OpenCV video metadata while always releasing `cv2.VideoCapture` resources.
- Deterministically samples frames at `sampling_interval_seconds` (`2.0s` default) up to `max_extracted_frames` (`12` default) into `frames_dir`, recording `source_video_path` and `frame_timestamp_seconds` on each `video_frame` `MediaRecord` and running quality checks on each extracted frame.
- **Limitation:** Sampled frames do not represent every moment of a video, and codec decoding depends on the OpenCV backend available in the host environment (verified with MJPG `.avi` in headless OpenCV `4.11.0`).

## Explainable Damage Severity & Relief Priority Scoring

Implemented in the `scoring/` package (`scoring/severity.py`, `scoring/relief_priority.py`, `scoring/explanations.py`).

> **Prototype Disclaimer:** The scoring system is an experimental, configurable **prototype decision-support heuristic** and is **not scientifically validated**. Do not treat its outputs as an officially approved disaster-management formula or a substitute for authorised relief decisions.

### 1. Severity vs. Relief Priority

- **Damage Severity (`DamageSeverityScore`):** Summarises visible physical building and road damage supported by `analysable` imagery. Missing or `unusable` evidence is never converted into zero damage (`None` when insufficient).
- **Relief Priority (`ReliefPriorityScore`):** A separate 0–100 location-level triage indicator combining building severity, road severity, explicit road connectivity disruption (`blocked_or_impassable`), and evidence reliability/human-verification state.

### 2. Severity Normalisation & Location Aggregation

| Severity Label | Numeric Value | Normalised (0–100) |
| --- | ---: | ---: |
| `none` | `0` | `0.0` |
| `minor` | `1` | `25.0` |
| `moderate` | `2` | `50.0` |
| `major` | `3` | `75.0` |
| `destroyed` | `4` | `100.0` |

- **Independent Domain Aggregation:** Building observations and road observations are averaged separately across independent evidence units before combining. Repeated assessments of the same `media_id` keep only the latest assessment, and `video_frame` records sharing a `source_video_path` are collapsed into one video-pass unit so multiple frames from a single video do not count as independent ground-truth incidents. Cross-image spatial deduplication across separate still photos is not yet implemented.
- **Combined Severity Formula:** Normalised weighted average of available domain scores using `building_severity_weight = 0.55` and `road_severity_weight = 0.45` (from `ScoringWeightsConfig`). If one domain has no valid observations, weights renormalise over the available domain rather than treating missing observations as `0`.

### 3. Relief Priority Formula, Default Weights & Tier Thresholds

Default configurable weights (`ScoringWeightsConfig`, normalised over active non-missing components):

| Contributor | Default Weight | Source |
| --- | ---: | --- |
| `building_severity` | `0.40` | Analysable building severity (0–100) |
| `road_severity` | `0.25` | Analysable road severity (0–100) |
| `road_connectivity_disruption` | `0.25` | Share of road-observed units marked `blocked_or_impassable` (0–100) |
| `evidence_reliability` | `0.10` | Analysable share & human-verification state (0–100) |

Default tier thresholds (`ReliefPriorityThresholdsConfig`):
- `critical`: `>= 75.0`
- `high`: `>= 50.0` and `< 75.0`
- `medium`: `>= 25.0` and `< 50.0`
- `low`: `< 25.0`
- `insufficient_data`: `priority_score = None` when analysable evidence `< min_analysable_evidence` (`1` by default) or no building/road domain observations exist.

### 4. Quality & Human Verification Rules

- **`analysable`:** Eligible for severity and priority scoring.
- **`uncertain`:** Counted in `uncertain_image_count` and disclosed in explanations; excluded from analysable damage averages rather than silently treated as `analysable`.
- **`unusable` / `rejected_unusable`:** Excluded from damage scoring; never treated as zero damage.
- **`pending_review`:** Disclosed in `human_review_counts` and plain-language notes as provisional.
- **`approved` / `overridden`:** `approved` preserves AI findings; `overridden` applies human severity overrides during scoring while keeping the original AI assessment unchanged in SQLite.

### 5. Structured Explanation Example

Every calculated score attaches a `ScoreExplanation` (persisted in `structured_explanation_json`) containing `component_values`, `component_weights`, `weighted_contributions`, `evidence_counts`, `quality_counts`, `human_review_counts`, `missing_or_excluded_evidence`, `final_score`, `priority_tier`, and `plain_language_explanation`.

```json
{
  "score_kind": "relief_priority",
  "component_values": {
    "building_severity": 75.0,
    "road_severity": 50.0,
    "road_connectivity_disruption": 100.0,
    "evidence_reliability": 100.0
  },
  "component_weights": {
    "building_severity": 0.4,
    "road_severity": 0.25,
    "road_connectivity_disruption": 0.25,
    "evidence_reliability": 0.1
  },
  "weighted_contributions": {
    "building_severity": 30.0,
    "road_severity": 12.5,
    "road_connectivity_disruption": 25.0,
    "evidence_reliability": 10.0
  },
  "final_score": 77.5,
  "priority_tier": "critical"
}
```

## AI Assessment Pipeline (Gemini + Optional Roboflow)

Implemented in the `ai/` package (`ai/prompts.py`, `ai/gemini_client.py`, `ai/roboflow_client.py`, `ai/assessment_pipeline.py`).

### Pipeline Flow

`Uploaded image → Image quality check → AI assessment → Structured validation → Database persistence → Existing scoring engine → Human review when required`

### Gemini Setup & Configuration

1. **Create an API key:** Open Google AI Studio (`https://aistudio.google.com/`), create a Gemini API key, and keep it private. Never commit `.env` or share keys in logs/prompts.
2. **Create your local `.env`:**
   ```bash
   cp .env.example .env
   ```
3. **Configure `GEMINI_API_KEY` and an API-verified `GEMINI_MODEL`:**
   Availability of a model name in the AI Studio playground does not automatically guarantee your API tier/account has access to that exact identifier or quota headroom.
   - **Verified working default:** `gemini-3.5-flash` (pre-configured in `.env.example`; validated end-to-end across genuine aerial disaster scenes with structured JSON output).
   - **Other candidate models:** Check current model IDs and rate limits at `https://ai.google.dev/gemini-api/docs/models` (for example `gemini-2.5-flash` or `gemini-3.5-flash-lite`; note that newer preview/high-demand IDs such as `gemini-3.8-flash` have experienced Free Tier `429`/`503` limits during validation).
   Set `GEMINI_MODEL` in `.env` to the model ID enabled on your API account (plus optional `GEMINI_TIMEOUT_SECONDS=30.0`, `GEMINI_MAX_RETRIES=2`, `GEMINI_RETRY_BACKOFF_SECONDS=1.0`).

### Optional Roboflow Setup & Capability Gate

Roboflow (`inference-sdk`) is **optional** and **disabled by default**. It activates only when `ROBOFLOW_API_KEY`, `ROBOFLOW_MODEL_ID`, and an explicit `ROBOFLOW_VERIFIED_CLASSES` mapping (`class_label:building|road`) are configured in `.env`. Generic building or road object detectors are never assumed to identify cyclone damage, and unmapped labels are ignored.

### Common Errors & Troubleshooting

- **Missing or placeholder `GEMINI_API_KEY` / `GEMINI_MODEL` (`GeminiConfigurationError` / HTTP 401–403):** Confirm `.env` exists locally (copied from `.env.example`) with a valid Google AI Studio key and `GEMINI_MODEL=gemini-3.5-flash`. Never hardcode secrets or commit `.env`. When unconfigured, quality checks and original file preservation still run while AI safely records `assessment_status="failed"` requiring human review (no zero-damage fabrication).
- **Invalid or inaccessible model ID (`GeminiUnsupportedModelError` / HTTP 404 or 400):** `GEMINI_MODEL` is not enabled for your API key/tier (never retried). Verify active model IDs in `ai.google.dev/gemini-api/docs/models` or revert to `gemini-3.5-flash`.
- **Quota exhaustion / rate limits (`GeminiRateLimitError` / HTTP 429 `RESOURCE_EXHAUSTED`):** Free Tier keys enforce strict requests-per-minute and requests-per-day limits (for instance 20 RPD on preview/flash quotas). Retried up to `GEMINI_MAX_RETRIES`; if quota stays exhausted, wait for quota reset or upgrade billing tier — affected uploads remain preserved and flagged as failed for retry/review rather than fabricated as undamaged.
- **Request timeouts or transient server demand (`GeminiTimeoutError` / HTTP 503):** High-resolution aerial images may take several seconds to upload/infer; increase `GEMINI_TIMEOUT_SECONDS` (e.g., `60.0`) or `GEMINI_MAX_RETRIES` in `.env`, or try a lower-latency verified model such as `gemini-3.5-flash`.
- **Roboflow shows `Disabled` in sidebar:** Expected unless `ROBOFLOW_API_KEY`, `ROBOFLOW_MODEL_ID`, and `ROBOFLOW_VERIFIED_CLASSES` are all configured. Gemini-only multimodal assessment works normally without Roboflow.
- **Missing RescueNet images (`data/real_test/images/` empty after clone):** Genuine RescueNet test imagery (`CC BY-NC-ND 4.0`) is excluded by `.gitignore` so third-party dataset binaries are not committed to Git. Follow [data/real_test/ATTRIBUTION.md](data/real_test/ATTRIBUTION.md) and [docs/PILOT_DEMO.md](docs/PILOT_DEMO.md) to re-download `segmentation-testset.zip` and verify SHA-256 hashes against `data/real_test/manifest.json`.
- **Offline map tiles or missing simulated preview images:** If OpenStreetMap tiles cannot load offline, Folium markers, severity legends, popups, and excluded-location lists remain functional (or set `AEROTRIAGE_MAP_TILE_URL` for a local/custom tile endpoint). Simulated locations (`ODI-SIM-*`) intentionally point to non-existent placeholder sample paths and render an informational notice rather than broken evidence.

### Single-Image Assessment Usage

```python
from ai.assessment_pipeline import assess_media
from db.database import init_database
from processing.image_ingestion import ingest_image

init_database()
ingested = ingest_image(location_code="ODI-WARD-01", source_path="aerial.jpg")
result = assess_media(ingested.media.media_id)
```

### Quality Gate, Validation & Evidence Combination

- **Quality Gate:** `assess_media()` runs or reads `ImageQualityAssessment` before any AI call. `unusable` or missing/unreadable files skip Gemini and Roboflow, record an `assessment_skipped_reason`, and never fabricate zero-damage findings. `uncertain` images require human review and withhold automated location scoring.
- **Structured Validation:** Every Gemini response is validated via `GeminiAssessmentPayload` (reusing `BuildingDamageObservation` and `RoadDamageObservation` with `extra="forbid"`). Invalid JSON, missing fields, invalid severities, out-of-range confidences, timeouts, auth errors, or rate limits fail cleanly without creating zero-damage records.
- **Evidence Combination Policy:** Gemini observations and Roboflow bounding boxes remain separately identifiable, confidences are never averaged or treated as calibrated, conflicts between Gemini and Roboflow flag `has_model_conflict=True` and `human_review_required=True`, and Roboflow failures/disabling never block Gemini-only operation.
- **Human Review Rules:** `uncertain` quality, `uncertain` Gemini observations, model conflicts, or failed inference require human review (`human_review_required=True`). `submit_human_verification()` records explicit reviewer decisions (`approved`, `overridden`, `rejected_unusable`, `pending_review`) without fabricating reviewer names or timestamps.
- **Known Limitations:** Model-reported confidences are uncalibrated; single aerial images cannot establish hidden structural damage, casualties, or ground-truth relief quantities.

### Verification Status Matrix

- **Implemented and tested locally:** Quality gating, original-file preservation, SQLite persistence, historical scoring snapshots, schema validation.
- **Mock-tested:** Gemini API requests/errors, Roboflow capability gating/detections, end-to-end `assess_media()` pipeline, conflict detection, and human overrides.
- **Requires credentials:** Live Gemini multimodal inference (`GEMINI_API_KEY` + API-accessible `GEMINI_MODEL`).
- **Requires a verified external model:** Live Roboflow bounding-box detection (`ROBOFLOW_API_KEY` + `ROBOFLOW_MODEL_ID` + verified `ROBOFLOW_VERIFIED_CLASSES`).

## Folium Mapping & Geographic Visualisation

Implemented in the `mapping/` package (`mapping/map_data.py`, `mapping/markers.py`, `mapping/heatmap.py`, `mapping/street_view.py`, `mapping/map_builder.py`).

> **Scope Note:** The mapping package is a geographic presentation layer built on Folium and `streamlit-folium`, not a complete GIS or photogrammetry engine.

### Odisha Map, Coordinates & Provenance

- **Default Extent:** Centred on Odisha (`20.45°N, 85.10°E`, zoom `7`), automatically fitting bounds when multiple valid markers exist.
- **Coordinate Validation & Exclusion:** Only finite WGS84 coordinates (`-90 <= lat <= 90`, `-180 <= lon <= 180`) are plotted. Coordinates are **never** inferred from area names or randomly generated. Locations without valid coordinates remain accessible in `PreparedMapDataset.excluded_locations` with an explicit exclusion reason.
- **Provenance:** Uploaded (`user_supplied` / `exif`) and simulated (`simulated_sample`) records are plotted in separate layers, and a visible warning banner is rendered whenever simulated sample coordinates are present.

### Markers, Severity Legend & Layer Controls

- **AQI-Style Damage Severity Legend:**
  - `#DC2626` (Red): Major / Severe (`75–100`)
  - `#EA580C` (Orange): Moderate (`50–74`)
  - `#EAB308` (Yellow): Minor (`25–49`)
  - `#16A34A` (Green): None / Minimal (`0–24`)
  - `#6B7280` (Grey): `Insufficient evidence / Not available` (missing scores are never rendered as zero)
- **Separation of Severity & Relief Priority:** `Assessed Locations (Combined Severity)`, `Building Damage Severity`, `Road Damage Severity`, `Relief Priority Markers (Prototype Heuristic)`, and `Simulated Sample Locations (Demo Only)` are independent toggleable `folium.LayerControl` layers. Popups show sanitized location info, evidence/review counts, and safe media IDs without exposing API keys or internal filesystem paths.

### Geographic Aggregation Safeguards

- The optional `HeatMap` density layer is enabled **only** when at least `min_points_for_heatmap` (`5` by default) plotted locations have valid coordinates and non-`None` `combined_damage_severity`.
- Locations without valid coordinates never contribute to aggregation, and simulated points label the layer `[SIMULATED DATA]`. Aggregated zones do not represent entire village boundaries.

### Street-Level View & Tile Connectivity Limitations

- **External Street-Level Link (`mapping/street_view.py`):** Generates an external Google Maps Street View URL from validated coordinates only (`available=False` when missing/invalid). Aerial imagery is never presented as street-level imagery, no imagery is scraped, no paid Street View API is embedded, and coverage is not guaranteed by the external provider.
- **Tiles & Connectivity:** Defaults to OpenStreetMap (`© OpenStreetMap contributors`) and supports custom tile servers via `AEROTRIAGE_MAP_TILE_URL` / `AEROTRIAGE_MAP_TILE_ATTRIBUTION`. If external tile servers are offline at a hackathon venue, markers, popups, and the legend overlay remain usable over a neutral background (`offline_fallback_enabled=True`).

## Streamlit Application & Launch Instructions

Implemented in [app.py](app.py) and the `ui/` package (`ui/styles.py`, `ui/components.py`, `ui/services.py`, `ui/navigation.py`, `ui/dashboard.py`, `ui/upload.py`, `ui/location_comparison.py`, `ui/location_detail.py`, `ui/verification.py`, `ui/map_view.py`, `ui/live_scan.py`).

### Dashboard Sections

1. **Overview:** Separated Uploaded vs. Simulated Odisha summary metrics and quick links to location reports.
2. **Feed Images for a Report:** Primary user-controlled workflow for creating/selecting uploaded locations, uploading multiple images/videos, running quality safeguards + Gemini (+ optional Roboflow) assessment, and inspecting per-file status with rerun duplicate protection.
3. **Location Comparison:** Filterable, sortable table of latest snapshots across all locations (retaining insufficient-evidence locations without fabricated rankings) with one-click report opening.
4. **Damage Reports:** Detailed per-location report with separated Building vs. Road damage observations, separated Severity vs. Prototype Relief Priority + `ScoreExplanation` breakdown, bounding-box overlays (only when real detections exist), verified before-and-after comparison pairs, and safe preserved-original downloads.
5. **Human Verification Centre:** Review queue for uncertain, unusable, failed, and model-conflicted assessments requiring explicit reviewer identity (`approved`, `overridden`, `rejected_unusable`, `pending_review`).
6. **Geographic Map:** Interactive Folium + `streamlit-folium` Odisha map with separate severity/priority/simulated layers, excluded-locations list, and external Street View links.
7. **Live Disaster Reports — Coming Soon:** Honest Mode 2 future-extension notice (no fabricated live feeds or automatic drone streams).

### Launch Streamlit

Using `uv` (cross-platform):

```bash
uv run streamlit run app.py
```

Or using the local Windows virtual environment directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Theme styling uses `.streamlit/config.toml` (light palette) combined with custom badge/sidebar CSS in `ui/styles.py`. For a complete 5-minute pilot demonstration script and RescueNet / simulated data setup instructions, see [docs/PILOT_DEMO.md](docs/PILOT_DEMO.md).

### Demo, Offline & Known Limitations

- **Demo Data & Pilot Script:** Click **Seed Simulated Odisha Sample Data** in the sidebar to inspect 4 clearly tagged `SIMULATED` Odisha locations (`ODI-SIM-PURI-01`–`04`). Missing placeholder files are explicitly disclosed (`data/simulated_samples/...`), and simulated records stay isolated from uploaded records. See [docs/PILOT_DEMO.md](docs/PILOT_DEMO.md).
- **Offline Map:** If external map tiles or Google Maps Street View links are unreachable offline, markers, popups, legend, and excluded-location summaries remain functional.
- **AI & Scoring:** Model confidences are uncalibrated; default scoring weights and thresholds are unvalidated prototype heuristics, not official disaster-management formulas.

## Running Tests

Run the full offline test suite (no external API keys or network calls required; opt-in `live_api` tests are deselected by default via `pyproject.toml`):

```bash
uv run pytest -v
```

Or on Windows PowerShell via `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run Step 3 processing tests:

```bash
uv run pytest tests/test_image_quality.py tests/test_image_ingestion.py tests/test_video_processing.py -v
```

Run Step 4 scoring tests:

```bash
uv run pytest tests/test_severity_scoring.py tests/test_relief_priority.py -v
```

Run Step 5 AI pipeline mocked tests (no API credentials required):

```bash
uv run pytest tests/test_gemini_client.py tests/test_roboflow_client.py tests/test_assessment_pipeline.py -v
```

Run Step 6 mapping tests (offline, no network requests):

```bash
uv run pytest tests/test_map_data.py tests/test_map_builder.py tests/test_street_view.py -v
```

Run Step 7 Streamlit UI integration tests (`AppTest`, no live API keys required):

```bash
uv run pytest tests/test_ui_navigation.py tests/test_ui_dashboard.py tests/test_ui_upload.py tests/test_ui_verification.py tests/test_ui_reports.py tests/test_ui_map.py -v
```

Run Step 8 opt-in live API smoke tests (requires real `.env` credentials; deselected by default):

```bash
.\.venv\Scripts\python.exe -m pytest tests/integration -m live_api -v
```

Note: The built-in live smoke test uses a synthetic noise+grid image solely to verify API connectivity, structured validation, persistence, and safe uncertainty withholding (`severity_score=None`, `human_review_required=True`). To also test a genuine local aerial photograph without committing media, set `AEROTRIAGE_LIVE_TEST_IMAGE=path\to\aerial.jpg` before running the `live_api` command. Real-world damage interpretation remains to be validated manually on genuine aerial imagery.

## Important Safeguards & Disclaimers

- **Image quality gating:** Images are classified as `analysable`, `uncertain`, or `unusable`. An `unusable` image is never treated as evidence of no damage and is routed for human review with links to the preserved original file.
- **Scoring:** Damage severity and location-level relief priority are scored separately using configurable heuristic weights. Default weights are **not** scientifically validated.
- **Sample data:** Any built-in demonstration locations or coordinates are explicitly labelled as **simulated**.
