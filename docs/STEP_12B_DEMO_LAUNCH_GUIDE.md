# AeroTriage Odisha — Step 12B Repeatable Demo Environment & Launch Guide

This guide documents how to reliably launch, demonstrate, recover, and run offline or optional live-AI presentations of **AeroTriage Odisha — AI-Assisted Aerial Damage Analysis & Relief Prioritisation**.

---

## 1. Quick Launch Command & Launcher Script

- **PowerShell Launcher Script:** [scripts/launch_demo.ps1](../scripts/launch_demo.ps1)
- **Recommended Presentation Launch Command (from repository root):**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch_demo.ps1
```

**Optional Flags:**
- `-Port 8502` — Override the default Streamlit port (`8501`).
- `-ResetFromBackup` — Restore `data\demo\aerotriage_demo.db` from `data\demo\aerotriage_demo_backup.db` cleanly before starting (useful after a rehearsal upload or human verification test).
- `-Headless` — Run Streamlit with `--server.headless true`.

**What the Launcher Does Safely:**
- Sets process-scoped environment variables (`AEROTRIAGE_DB_PATH`, `AEROTRIAGE_UPLOADS_DIR`, `AEROTRIAGE_FRAMES_DIR`) pointing exclusively to gitignored `data\demo\`.
- Leaves the empty default workspace database ([data/aerotriage.db](../data/aerotriage.db)) and [data/uploads/](../data/uploads/) completely untouched.
- Never prints `.env` contents or API keys and never silently seeds or overwrites records unless `-ResetFromBackup` is explicitly passed.

---

## 2. Demo Database Location, Contents & Provenance

| Attribute | Verified Value |
| :--- | :--- |
| **Active Demo Database** | `C:\Users\LENOVO\.gemini\antigravity\scratch\aerotriage-odisha\data\demo\aerotriage_demo.db` *(gitignored via `.gitignore` line 21 `*.db` and line 26 `data/demo/`)* |
| **Immutable Recovery Backup** | `C:\Users\LENOVO\.gemini\antigravity\scratch\aerotriage-odisha\data\demo\aerotriage_demo_backup.db` |
| **Source Database Preserved** | Copied verbatim from verified `step11_pilot_ui.db` (`225,280` bytes, `SHA-256` prefix `a6ef990018469898...`) |
| **Location Breakdown (`14` Total)** | `10` **Uploaded (`DataOrigin.UPLOADED`)** genuine RescueNet scenes (`RN-S10-*`, `coordinates = None`) + `4` **Simulated (`DataOrigin.SIMULATED`)** Odisha sample locations (`ODI-SIM-PURI-01`..`04`) |
| **Media Breakdown (`18` Total)** | `10` preserved unmodified RescueNet original JPEGs (all verified present on disk via existing `preserved_original_path`) + `8` simulated metadata placeholders (`data/simulated_samples/...`) |
| **Assessment Breakdown (`17` Total)** | `15` completed (`10` live `gemini-3.5-flash` RescueNet assessments + `5` simulated) + `2` `skipped_unusable` pre-AI gated items; `0` failed assessments |
| **Human Verification State (`7` Rows)** | `RN-S10-10955` (`approved`), `RN-S10-11117` (`overridden`: building overridden to `none` while preserving AI `destroyed`), `RN-S10-11616` (`rejected_unusable` → `insufficient_data`), plus `4` flagged items still pending live review (`RN-S10-11272`, `RN-S10-10844`, `RN-S10-11257`, `ODI-SIM-GANJ-04`) and simulated seed reviews on `ODI-SIM-PURI-01`/`GANJ-04` |

> **Provenance Separation Guarantee:** Uploaded RescueNet imagery (`RN-S10-*`) strictly maintains `coordinates = None` and depicts external UAV benchmark scenes (no synthetic Odisha GPS). Simulated Odisha map records (`ODI-SIM-PURI-01`, `ODI-SIM-KEND-02`, `ODI-SIM-BALA-03`, `ODI-SIM-GANJ-04`) carry explicit `SIMULATED DEMO DATA` tags and `source = "simulated_sample"`.

---

## 3. Synthetic Blurred / Unusable Test Fixture

- **Fixture Path:** `C:\Users\LENOVO\.gemini\antigravity\scratch\aerotriage-odisha\data\demo\fixtures\synthetic_unusable_blurred.png` *(gitignored via `data/demo/`)*
- **Provenance:** Generated completely **from scratch** via pure `numpy` + `cv2.GaussianBlur` + `PIL` (`960×640` synthetic dark geometric scene — contains **zero** RescueNet or third-party dataset pixels).
- **Verified Quality Classification (`assess_image_quality`):**
  - `status`: `unusable` (`QualityStatus.UNUSABLE`)
  - `dimensions`: `960x640` (passes minimum resolution, ensuring blur triggers cleanly)
  - `blur_score` (Laplacian variance): `0.41` (`< 30.00` threshold)
  - `haze_score`: `0.371` | `obstruction_score`: `0.125`
  - `issues`: `['blur', 'haze']`
  - `unusable_reason`: `Severe blur (Laplacian variance 0.41 < 30.00)`
- **Pre-AI Gate Verification:** Uploading this fixture stops strictly before Gemini (`0` API calls consumed), persists a single `skipped_unusable` placeholder (`human_review_required = True`), and records `combined_damage_severity = None` (`Insufficient Data` rather than zero damage).

---

## 4. Two Demonstration Modes

### Mode A — Offline-Safe Demonstration (Default & Recommended — Zero API Calls Required)

1. Start the app with `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch_demo.ps1`.
2. **Overview:** Point out `10` Uploaded Operational Records (`gemini-3.5-flash`) strictly separated from `4` Simulated Odisha Demonstration Records (`SIMULATED DEMO DATA`).
3. **Feed Images for a Report (Live Zero-Quota Upload):**
   - Select `"Create new uploaded location"` (e.g., `DEMO-BLUR-CHECK`, Puri, GPS unchecked).
   - Upload `data\demo\fixtures\synthetic_unusable_blurred.png`.
   - Click **`Run Quality Check & AI Assessment`**.
   - Show `"Unusable — assessment skipped"` (`Severe blur (Laplacian variance 0.41 < 30.00)`), single `skipped_unusable` row, and `Not available` severity / `Insufficient Data` priority with **0 Gemini quota spent**.
4. **Human Verification Centre:**
   - Filter by `"Pending review only"` to show queued RescueNet items (`RN-S10-11272`, `RN-S10-10844`, `RN-S10-11257`, plus `DEMO-BLUR-CHECK` / `ODI-SIM-GANJ-04`).
   - Optionally demonstrate live approval/override on a pending item (e.g., `RN-S10-11272`), OR open `All flagged items` to inspect the preserved original AI observation (`DESTROYED`) alongside the human override (`none`) on `RN-S10-11117` and rejection (`rejected_unusable`) on `RN-S10-11616`.
5. **Damage Reports & Location Comparison:**
   - Open `RN-S10-10838` or `RN-S10-11117` to inspect original preserved RescueNet imagery (`Download Preserved Original`), separated **Physical Damage Severity** vs. **Prototype Relief Priority** (`is_scientifically_validated = False`), and `ScoreExplanation` expanders.
   - Switch to **Location Comparison** (`14`+ rows; rejected/pending rows display `Not available` / `Insufficient evidence` rather than `0`).
6. **Geographic Map & Coming Soon:**
   - View coastal Odisha simulated markers (`ODI-SIM-PURI-01`..`03`) + **Locations Excluded from Map** listing all `coordinates = None` RescueNet sites without fabricated GPS.
   - Show **Live Disaster Reports — Coming Soon** remains honestly unimplemented.

### Mode B — Optional Live AI Demonstration *(Only After Confirming API Quota Availability)*

1. Manually check your Gemini API quota first (Section 5 below).
2. Confirm `.env` uses `GEMINI_MODEL=gemini-3.5-flash` and Roboflow remains optional/disabled unless explicitly configured.
3. Under **Feed Images for a Report**, create a location and upload one unmodified clear RescueNet image from `data\real_test\images\` (e.g. `10838.jpg`) and click **`Run Quality Check & AI Assessment`**.
4. If quota runs out mid-session (`HTTP 429`), point out that AeroTriage records `assessment_status = "failed"` and `human_review_required = True` without fabricating zero damage, then continue the presentation seamlessly with persisted Mode A records.

---

## 5. Checking Gemini API Quota Manually (Without Burning Quota)

Do **not** send test inference calls simply to check quota. Inspect usage directly in Google AI Studio:

1. Open Google AI Studio / Developer Rate-Limit dashboard: `https://ai.dev/rate-limit` (or `https://aistudio.google.com/` → **API Keys** / **Usage & Billing / Rate limits**).
2. Locate the active project key corresponding to `.env` and inspect the **Free Tier `generate_content` requests per day (RPD)** and **RPM** counters for `gemini-3.5-flash`.
3. Only run Mode B live inference if RPD shows available remaining requests (`> 0`). Otherwise stay strictly in **Mode A (Offline-Safe Demonstration)**.
4. `.env` configuration summary: `GEMINI_API_KEY` is loaded from `.env` (never committed or echoed), `GEMINI_MODEL` remains `gemini-3.5-flash`, and failed API calls always map safely to `assessment_status = "failed"` with `building_damage = None`, `road_damage = None`, and `human_review_required = True`.

---

## 6. Backup & Recovery Plan

| Scenario | Immediate Action |
| :--- | :--- |
| **PowerShell launcher fails (`ExecutionPolicy` or script error)** | Run direct env-isolated fallback in PowerShell:<br>`$env:AEROTRIAGE_DB_PATH="data\demo\aerotriage_demo.db"; $env:AEROTRIAGE_UPLOADS_DIR="data\demo\uploads"; $env:AEROTRIAGE_FRAMES_DIR="data\demo\uploads\extracted_frames"; .\.venv\Scripts\python.exe -m streamlit run app.py` |
| **Reset / recover demo DB after rehearsal** | Re-launch with `-ResetFromBackup` or copy manually:<br>`Copy-Item -Force data\demo\aerotriage_demo_backup.db data\demo\aerotriage_demo.db` |
| **Switch immediately to offline-safe demo on stage** | Stop attempting new clear-image uploads; refresh browser and continue seamlessly with the pre-persisted `RN-S10-*` assessments and `data\demo\fixtures\synthetic_unusable_blurred.png`. |
| **Missing uploaded image files on another machine** | If `preserved_original_path` (`C:\Users\LENOVO\...\uploads\...`) is absent on a different PC, click **Seed Simulated Odisha Sample Data** on an empty DB, or re-ingest RescueNet images from `data\real_test\images\`. Missing files render explicit UI warnings cleanly without crashing. |
| **Gemini HTTP `429`, `503`, or `504` occurs during live click** | Explain that retries failed safely (`assessment_status = "failed"`, zero damage never fabricated, item routed to Human Verification Centre), and pivot back to persisted `RN-S10-10838` / `RN-S10-11117` reports. |
| **No internet access at venue** | App runs 100% locally on `http://localhost:8501` in Mode A. OpenStreetMap background tiles may fail to fetch offline, but Folium markers, severity color legend, popups, and the **Locations Excluded from Map** table still function (`offline_fallback_enabled = True`). |

---

## 7. Known Limitations

1. **Free Tier Gemini Daily Quota:** Prior Step 11 testing hit the Free Tier 20 RPD ceiling (`HTTP 429 RESOURCE_EXHAUSTED`), requiring quota reset verification or billing upgrade before Mode B live inference.
2. **Roboflow Disabled by Default:** Optional object-detection bounding boxes are omitted (`Roboflow: Disabled`) unless a verified damage-specific Roboflow model and `ROBOFLOW_VERIFIED_CLASSES` mapping are explicitly configured.
3. **Experimental Priority Weights:** Relief priority weights (`0.40/0.25/0.25/0.10`) and quality thresholds are configurable engineering prototypes (`is_scientifically_validated = False`) and not scientifically calibrated disaster-management standards.
4. **Absolute Local Image Paths in Persisted Demo DB:** `preserved_original_path` entries inside `aerotriage_demo.db` point to existing verified local files under `C:\Users\LENOVO\.gemini\antigravity\brain\2260157e-29ee-4572-932e-23182c0160c7\scratch\step10_live_revalidation\uploads\`. This works reliably on this demo workstation; moving to another computer requires copying those local upload files alongside resetting DB paths or re-ingesting locally.
