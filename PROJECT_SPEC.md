# PROJECT SPEC: Survival Analysis of User Churn ("When Will Players Quit?")

## Who I am
3rd-year CSE (Data Science) student building a portfolio project for DS/ML internships. I must be able to explain every part in an interview, so keep code readable and explain decisions in 2-4 lines. Do not write long essays.

## Goal
Model TIME-TO-CHURN with survival analysis, handling right-censored data correctly. Deliver: Kaplan-Meier curves, Cox hazard ratios, predictive survival models, business insights, and a Streamlit app.

## Data
Sparkify small version (mini_sparkify_event_data.json, JSON lines) in data/raw/. I download it myself. If missing, tell me and wait. Never invent or fetch data from unverified sources.
Columns: userId, sessionId, ts (ms epoch), registration, page, level, auth, song, artist, length, itemInSession, gender, location, userAgent, method, status.
Churn event: page == "Cancellation Confirmation".

## Stack
Python 3.11, pandas, numpy, lifelines, scikit-survival, xgboost, shap, matplotlib, streamlit, pytest. Use a venv, pinned requirements.txt, fixed random seeds.

## Repo structure
churn-survival/
  data/raw, data/processed | notebooks/ | src/ (survival_targets.py, features.py, models.py, evaluate.py) | app/app.py | models/ | reports/figures/ | tests/ | README.md | PROGRESS.md | requirements.txt
Reusable logic goes in src/. Notebooks are for exploration and plots.

## EFFICIENCY RULES (to save my usage quota)
1. Work ONE phase at a time. At the end of each phase: give a 5-line summary, then STOP and wait for my approval.
2. Be concise. No long explanations unless I ask. One short plain-English note per new concept (censoring, hazard, etc).
3. Never print large dataframes or long logs. Use .head(5), .shape, and summary stats only.
4. Develop on a 10-20% user sample. Run on full data only when I say "final run".
5. Do not re-read or rewrite files that haven't changed. Edit only what's needed.
6. Cache heavy outputs (processed features, trained models) to disk and reuse them.
7. At the end of each phase, update PROGRESS.md (max 15 lines): decisions made, files created, current state, next step. Read PROGRESS.md at the start of every new session instead of relying on chat history.
8. If a step fails twice, stop and ask me instead of retrying repeatedly.

## CORRECTNESS RULES
1. Never fabricate results. Every number must come from code actually run. Flag anything suspicious.
2. No leakage: features use ONLY the first N days per user (default 7). Add a unit test proving no feature uses events after the cutoff.
3. Split train/test BY USER, stratified on the event flag. Fit scalers/imputers on train only.
4. When there is a design choice (churn definition, window length, early churners), give 2-3 options in one line each with trade-offs and ask me to choose.

## PHASES

### Phase 0: Setup
Repo structure, venv, requirements, .gitignore (exclude data/ and models), README skeleton, PROGRESS.md. Verify data exists; print schema, row count, date range.

### Phase 1: Survival targets
Clean data (drop empty userId, parse ts, dedupe). Per user: start_time, observation_end, churn_time. Build `duration` (days) and `event` (1 = churned, 0 = censored). Handle users who churn inside the feature window (ask me to choose approach). Report: users, churn rate, censoring rate, median duration. Explain censoring in 3 lines. Deliverable: src/survival_targets.py + tests.

### Phase 2: EDA (notebook 01)
Activity over time, sessions per user, session length, page frequencies, churned vs censored, free vs paid. Five short observations.

### Phase 3: Leakage-safe features
From the first-N-days window: sessions/day, songs per session, active days, total listening time, early-vs-late activity trend, add_friend/add_to_playlist counts, thumbs_down/error/help/downgrade/roll_advert counts, level, distinct artists, gender, OS/browser from userAgent, state. Handle missing values, encode categoricals, check multicollinearity. Save data/processed/features.parquet. Add the leakage test.

### Phase 4: Kaplan-Meier (notebook 02)
Overall KM with CI, median survival, KM by segment (free/paid, high/low early engagement, device), log-rank tests. State the steepest drop-off in plain English.

### Phase 5: Cox PH (notebook 03)
CoxPHFitter with small penalizer. Hazard-ratio table and forest plot. Interpret top 5 effects. Check proportional hazards assumption; if violated, apply one remedy and explain why.

### Phase 6: Predictive models (notebook 04)
Cox PH baseline, Random Survival Forest, Gradient Boosted Survival, and an XGBoost binary baseline ("churn within 30 days"). Grouped-by-user CV. Evaluate on the test set: concordance index, integrated Brier score, time-dependent AUC, calibration plot. One comparison table. Permutation importance or SHAP for the best model. Brief error analysis.

### Phase 7: Business insights (notebook 05)
Risk windows, top drivers, expected lifetime by segment, one what-if scenario labeled as model-based (not causal).

### Phase 8: Streamlit app
3 pages: KM curves by segment; player profile -> predicted survival curve + risk score; model comparison and findings. Load saved models. Give deploy instructions.

### Phase 9: README and cleanup
README: problem, why survival analysis, dataset, method, results table, figures, limitations (music streaming as a proxy for games; no causal claims), how to run. Run pytest.

## OPTIONAL (only if I explicitly ask, in a separate session)
- Synthetic game simulator (src/simulate.py) with planted hazard effects to check that Cox/RSF recover known coefficients.
- Resume bullets (real numbers only), 1-minute project pitch, 10 interview Q&As.

Start with Phase 0 and Phase 1 only, then stop.