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
uv python install 3.12
uv sync --dev
```

Copy `.env.example` to `.env` and set your own credentials locally (never commit `.env`):

```bash
cp .env.example .env
```

Required environment variables:
- `GEMINI_API_KEY`
- `GEMINI_MODEL` (configurable in `.env` for testing models in Google AI Studio)
- `ROBOFLOW_API_KEY`
- `ROBOFLOW_MODEL_ID`

## Running Tests

```bash
uv run pytest
```

## Important Safeguards & Disclaimers

- **Image quality gating:** Images are classified as `analysable`, `uncertain`, or `unusable`. An `unusable` image is never treated as evidence of no damage and is routed for human review with links to the preserved original file.
- **Scoring:** Damage severity and location-level relief priority are scored separately using configurable heuristic weights. Default weights are **not** scientifically validated.
- **Sample data:** Any built-in demonstration locations or coordinates are explicitly labelled as **simulated**.
