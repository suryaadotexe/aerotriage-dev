# AeroTriage Odisha — Reproducible Pilot Demonstration Guide

This guide provides a reproducible demonstration workflow for **AeroTriage Odisha — AI-Assisted Aerial Damage Analysis & Relief Prioritisation**.

It enforces a strict separation between **explicitly labelled `SIMULATED` Odisha records** and **genuine uploaded/validation imagery**, and complies with the **`CC BY-NC-ND 4.0`** license of the RescueNet benchmark dataset by keeping third-party dataset binaries out of Git.

---

## 1. Provenance & Data Separation Matrix

| Data Category | Provenance Tag (`DataOrigin`) | Where Stored | Geographic Coordinates | Purpose in Demo |
| :--- | :--- | :--- | :--- | :--- |
| **Odisha Prototype Sample Data** (`ODI-SIM-PURI-01`, `ODI-SIM-KEND-02`, `ODI-SIM-BALA-03`, `ODI-SIM-GANJ-04`) | `simulated` (`SIMULATED DEMO DATA`) | Defined deterministically in [data/sample_odisha.py](../data/sample_odisha.py); seeded via sidebar button **Seed Simulated Odisha Sample Data** | 3 simulated coastal Odisha points (`simulated_sample`) + 1 deliberately omitted (`ODI-SIM-GANJ-04`) | Demonstrates district-level Folium map markers, mixed quality gates, pending reviews, and separated demo metrics without claiming real cyclone incidents. |
| **Curated External Aerial Benchmark Scenes** (RescueNet UAV post-Hurricane Michael imagery) | `uploaded` (`UPLOADED RECORD`) | Restored locally under `data/real_test/images/` (ignored by `.gitignore`); uploadable interactively via **Feed Images for a Report** | `None` (`Not available`) — coordinates are **never** fabricated or inferred from Odisha location names | Demonstrates real multimodal Gemini (`gemini-3.5-flash`) damage extraction, DJI MPO JPEG normalization, quality gating, human overrides, and missing-coordinate map exclusion. |
| **User-Uploaded Odisha Pilot Captures** | `uploaded` (`UPLOADED RECORD`) | SQLite `data/aerotriage.db` + preserved originals in `data/uploads/` | Operator-supplied (`user_supplied`) or verified EXIF (`exif`) when present; otherwise `None` | Primary operational workflow (**Mode 1: Feed Images for a Report**). |

---

## 2. Clean Preparation Before a Live Demo

### Option A: Offline / Quick Demo (Zero API Calls Required)

1. Launch Streamlit from a clean clone:
   ```powershell
   uv run streamlit run app.py
   ```
2. Open the app in your browser and click **Seed Simulated Odisha Sample Data** in the sidebar.
3. This idempotently populates the 4 `SIMULATED` Odisha locations (`ODI-SIM-PURI-01`, `ODI-SIM-KEND-02`, `ODI-SIM-BALA-03`, `ODI-SIM-GANJ-04`) across Overview, Location Comparison, Damage Reports, Human Verification Centre, and Geographic Map.

### Option B: Live Multimodal Demo (With Genuine Aerial Imagery & Gemini `gemini-3.5-flash`)

1. Ensure `.env` contains a valid `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-3.5-flash`.
2. Restore the un-committed RescueNet test images locally if not already in `data/real_test/images/`:
   - Download `segmentation-testset.zip` from the official RescueNet Figshare archive listed in [data/real_test/ATTRIBUTION.md](../data/real_test/ATTRIBUTION.md) (`https://ndownloader.figshare.com/files/40583084`).
   - Extract the 10 manifest images (`10807.jpg`, `10838.jpg`, `10844.jpg`, `10955.jpg`, `11117.jpg`, `11257.jpg`, `11272.jpg`, `11616.jpg`, `13076.jpg`, `13626.jpg`) unmodified into `data/real_test/images/` and verify SHA-256 hashes against [data/real_test/manifest.json](../data/real_test/manifest.json) (and optionally extract additional unseen `test-org-img/*.jpg` frames such as `11112.jpg` into a scratch directory).
   - Keep `data/real_test/images/` strictly untracked (ignored by `.gitignore`) to honor `CC BY-NC-ND 4.0`.

---

## 3. Recommended 7-Page Demonstration Sequence (~5 Minutes)

1. **Overview (`Overview`)**
   - Point out that **Uploaded Operational Records** and **Simulated Odisha Demonstration Records** never mix into combined totals.
   - Show the prominent `SIMULATED DEMONSTRATION DATA PRESENT` warning banner.
2. **Feed Images for a Report (`Feed Images for a Report`)**
   - Demonstrate creating a new uploaded location (leave GPS unchecked for external RescueNet imagery so `coordinates=None`, or toggle **Provide verified / user-supplied GPS coordinates (optional)** ON to show interactive coordinate entry without guesswork).
   - Upload a clear damaged aerial image (e.g., `10838.jpg` or `11112.jpg`) alongside a blurry/dark unusable capture (`Laplacian variance < 30.0`).
   - Show that the unusable image is stopped **before Gemini**, receives a single `skipped_unusable` placeholder requiring review (never fabricated as zero damage), while clear imagery receives structured building and road observations and scores.
3. **Human Verification Centre (`Human Verification Centre`)**
   - Show an uncertain or ambiguous assessment (e.g., `11117.jpg` shoreline debris flagged by Step 10 structural disaggregation checks, or `11616.jpg` hazy image).
   - Demonstrate submitting an explicit named decision (`approved`, `overridden` with separated building/road severity overrides, or `rejected_unusable` with mandatory rejection reason), proving that **original AI observations remain preserved** while location scores recalculate transparently.
4. **Damage Reports (`Damage Reports`)**
   - Open a location report to show:
     - Preserved original image download button (`SHA-256`-backed original preservation)
     - Physical Damage Severity (`building`, `road`, `combined`) kept strictly separate from **Prototype Relief Priority** (`is_scientifically_validated=False`)
     - Expandable `ScoreExplanation` JSON + plain-language breakdowns
     - Before/After pairs where present
5. **Location Comparison (`Location Comparison`)**
   - Sort and filter across simulated and uploaded locations; point out that locations with insufficient, rejected, or unreviewed uncertain evidence show `Not available` / `Insufficient evidence` rather than `0`.
6. **Geographic Map (`Geographic Map`)**
   - Point out simulated coastal Odisha markers (`ODI-SIM-PURI-01`, `ODI-SIM-KEND-02`, `ODI-SIM-BALA-03`) plotted under explicit simulated warning layers.
   - Scroll to **Locations Excluded from Map (Missing or Invalid Coordinates)** showing `ODI-SIM-GANJ-04` and all `RN-*` external images without coordinates—proving coordinates are never invented from location names.
7. **Live Disaster Reports (`Live Disaster Reports — Coming Soon`)**
   - Confirm Mode 2 is honestly labelled unimplemented rather than displaying fake live feeds.
