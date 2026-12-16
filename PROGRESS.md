# Project Progress

## Phases 0 - 9 & Audits A-C (Complete)
- Pipeline, notebooks, Streamlit app, audit (metrics reproduced), `docs/EXPLAINED.md`, README/MIT/lint (`ruff` 0 errors, `8/8` pytest pass).

## Phase D: Streamlit Cloud Deployment Prep (Complete)
- **Choice (b):** Bundled `app/data/features.parquet` (28.8 KB); [app.py](app/app.py) trains Cox PH & RSF at startup via `@st.cache_resource`, verified via fresh-clone `AppTest` and pinned `requirements.txt`.

## Phase E: Docker (Complete)
- **Artifacts:** Created minimal [Dockerfile](Dockerfile) (`python:3.11-slim`, 12 lines) and [.dockerignore](.dockerignore).
- **Test Status:** `docker` CLI is not installed in this environment, so build test was skipped; build/run commands provided.
- **Next Step:** Phase F: Resume bullets, 1-minute pitch, and LinkedIn post (all metrics source-cited).
