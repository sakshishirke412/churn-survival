# Project Progress

## Phases 0 - 9 & Audit (Complete)
- Complete pipeline, models, Streamlit app, and full Phase A audit (all claimed metrics reproduced).

## Phase B: Understanding Pack (Complete)
- Created `docs/EXPLAINED.md` (design choices, concepts, 10 Q&As, 5 weaknesses, 5 experiments).

## Phase C: Repo Polish (Complete)
- Polished `README.md`, added MIT `LICENSE`, fixed `ruff` warnings, verified `8/8` pytest pass, prepared git commands.

## Phase D: Streamlit Cloud Deployment Prep (Complete)
- **Choice (b):** Bundled `app/data/features.parquet` (28.8 KB); `app/app.py` trains Cox PH & RSF on startup via `@st.cache_resource` when `models/` is absent.
- **Verified:** Pinned `requirements.txt` for Python 3.11 (flagging `scikit-survival` & `shap` C-extension risk), tested fresh-clone `AppTest` in temp folder, and documented `share.streamlit.io` steps.
- **Next Step:** Phase E: Minimal `Dockerfile` and `.dockerignore`.
