# ⏱️ Survival Analysis of User Churn: "When Will Players Quit?"

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![Tests Passing](https://img.shields.io/badge/tests-8%20passed-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Lifelines](https://img.shields.io/badge/lifelines-0.30.0-orange.svg)](https://lifelines.readthedocs.io/)
[![Scikit-Survival](https://img.shields.io/badge/scikit--survival-0.25.0-red.svg)](https://scikit-survival.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.65.0-red.svg)](https://streamlit.io/)

🔗 **Live Demo:** [Interactive Streamlit Dashboard (Placeholder — Deploy Link Pending)](https://your-app-name.streamlit.app)

---

## 🎯 Problem Statement
In subscription services and gaming ecosystems, churn is a continuous **time-to-event process** rather than an instantaneous binary outcome. Traditional fixed-horizon classifiers ("churned within 30 days") drop users observed for less than 30 days (creating survivorship bias), discard *when* users leave, and mislabel active users as permanent non-churners. This project models continuous survival probabilities $S(t) = P(T > t)$ and instantaneous hazard rates $\lambda(t)$ on the Sparkify event-log dataset (used as a behavioral proxy for player telemetry) using strict first-7-day leakage-safe features to uncover early churn danger windows and score individual retention trajectories.

---

## 🏆 Predictive Model Benchmarks

Models were evaluated on a held-out **stratified 75/25 user test split** (`168` train / `57` test):

| Model | Paradigm | Test C-Index / AUC | Integrated Brier Score (IBS) | Mean Dynamic AUC |
| :--- | :--- | :---: | :---: | :---: |
| **Random Survival Forest (RSF)** | Non-linear Survival Ensemble | **0.6965** | **0.1053** | **0.6847** |
| **Cox Proportional Hazards** | Semi-parametric Regularized | **0.6884** | *N/A (Semi-param)* | *N/A* |
| **Gradient Boosted Survival (GBS)** | Boosted Survival Trees | **0.6640** | **0.1058** | **0.6661** |
| **XGBoost 30-Day Binary Baseline** | Classification (Fixed Horizon) | **0.6818** | **0.0377** *(Brier Loss)* | *N/A (Fixed 30d)* |

### Key Benchmark Takeaways:
- **Random Survival Forest** was the top-performing model (**C-index = 0.6965**), successfully modeling non-linear interactions between heavy consumption and recommendation friction.
- **Time-Dependent Dynamic AUC** demonstrates peak predictive discrimination during **Days 25–65 (AUC > 0.70)**, matching the exact timeframe where user churn accelerates.
- **Top Feature Drivers (Permutation Importance):** `daily_listening_hours`, `thumbs_down_per_day`, `active_days_ratio`, and `songs_per_session`.

---

## 📈 Key Figures

| Cohort Survival Trajectory (KM) | Model Benchmark Comparison | Churn Danger Window (Days 15–70) |
| :---: | :---: | :---: |
| ![Overall Kaplan-Meier Curve](reports/figures/02_km_overall.png) | ![Model Comparison](reports/figures/04_model_comparison.png) | ![Hazard Risk Windows](reports/figures/05_hazard_risk_windows.png) |

---

## 🚀 How to Run (5 Steps)

1. **Clone the repository:** `git clone https://github.com/sakshishirke412/churn-survival.git && cd churn-survival`
2. **Create and activate a Python 3.10 virtual environment:** `python -m venv .venv` (`source .venv/bin/activate` on Linux/macOS, `.venv\Scripts\Activate.ps1` on Windows)
3. **Install pinned dependencies:** `pip install -r requirements.txt`
4. **Download the dataset** (see Data Note below) into `data/raw/mini_sparkify_event_data.json` and run tests: `pytest tests/ -v`
5. **Launch the Streamlit dashboard:** `streamlit run app/app.py` (opens at `http://localhost:8501`)

> **Data Download Note:** Raw data (`mini_sparkify_event_data.json`, ~128 MB), processed parquets (`data/`), and serialized model binaries (`models/`) are excluded via `.gitignore` and not committed. Obtain the public **Sparkify Mini Event Dataset** (Udacity / Kaggle Sparkify dataset) and place it at `data/raw/mini_sparkify_event_data.json` before regenerating features or models from scratch.

---

## 💡 Business Findings & Operational Recommendations

### 1. The Critical Churn Danger Window (Days 15–70)
Analysis of the smoothed daily hazard function $\lambda(t)$ reveals that churn risk is not uniform:
- **Days 0–14:** Initial trial period; relatively low hazard rate.
- **Days 15–70 ("The Cliff"):** Hazard rate escalates rapidly, peaking between Day 45 and Day 65.
- **Day 75+ ("The Loyalty Plateau"):** Users who survive past 75 days enter a stabilized retention tier with a low baseline hazard rate.
- **Operational Action:** Automated retention programs (promotions, surveys, personalized playlists) must trigger between **Days 15 and 30**, before users enter the Day 50 churn spike.

### 2. Expected Customer Lifetime (RMST @ 120 Days)
- **Free Tier:** **102.1 days** of expected revenue tenure.
- **Paid Tier:** **103.0 days** of expected revenue tenure.
- **Friction Gap:** Low-friction users average **108.6 days** vs. **98.2 days** for high-friction listeners (~10.4-day difference in expected 120-day engagement).

### 3. What-If Counterfactual Simulation
A simulated 50% reduction in negative feedback actions (`thumbs_down_per_day`) on high-friction users projects an estimated **+0.4% to +1.2%** retention lift between Days 30 and 90.

---

## ⚠️ Limitations
- **Streaming Telemetry as a Proxy for Games:** Sparkify event logs (songs, sessions, ads, downgrades) serve as a proxy for player telemetry (matches, sessions, in-game ads, progression friction). While survival dynamics translate directly, game mechanics introduce social guilds, matchmaking ratings, and progression economies not present in music logs.
- **Associative vs. Causal Claims:** Hazard ratios and counterfactual simulations represent **associative statistical response surfaces**, not causal estimates. True business interventions must be validated via randomized controlled trials (A/B testing).
- **Small-Sample & Observation Window Caveats:** The cohort contains `225` unique users with `52` churn events (`57` users in the test split), yielding wider confidence intervals and limiting sub-segment statistical power; additionally, the 63-day log window means the `188.3`-day platform median relies on tail extrapolation rather than direct long-horizon observation.

---

## 📁 Repository Structure
```
churn-survival/
├── app/app.py                     # 3-page interactive Streamlit dashboard
├── docs/EXPLAINED.md              # Architecture, concepts, interview Q&As, experiments
├── notebooks/                     # 01_eda through 05_business_insights
├── reports/figures/               # High-resolution publication figures
├── src/                           # survival_targets, features, models, evaluate, simulate
├── tests/                         # Unit tests (leakage, survival targets, simulation)
├── LICENSE                        # MIT License
└── requirements.txt               # Pinned dependencies
```

---

## 📊 Dataset & Zero-Leakage Pipeline
- **Raw Data:** Sparkify music streaming event logs (`286,500` rows, `18` attributes, spanning 2018-10-01 to 2018-12-03).
- **Cohort Composition:** `225` unique valid users, `52` churn events (`23.11%` churn rate), `173` right-censored (`76.89%` censoring rate).
- **Strict Leakage Boundary:** Features are calculated strictly from the **first 7 days** of a user's activity ($t \le T_{\text{cutoff}}$). Any events occurring after Day 7 are provably excluded.
- **Handling Early Churners (< 7 days):** To avoid survivorship bias while preventing window inflation, early quitters are retained using rate-normalized metrics scaled by their active exposure span.
- **Unit Tested:** Verified with a dedicated mutation unit test asserting zero difference in computed features when injecting future post-cutoff events.

---

## 📄 License & Note
Licensed under the [MIT License](LICENSE).  
*Built with AI-assisted tooling for code scaffolding, verification, and documentation.*
