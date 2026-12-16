# 📖 churn-survival: Architecture, Concepts & Interview Playbook

A concise technical guide for the survival analysis user churn portfolio project. Explains code architecture, statistical theory, real-world metrics, project weaknesses, and self-guided experiments.

---

## 1. Design Choices in Code: Where & Why

| Design Choice | Location in Code (File & Function) | Architectural Rationale |
| :--- | :--- | :--- |
| **Churn Definition** | [`src/survival_targets.py`](../src/survival_targets.py#L55-L65) in `compute_survival_targets()` | Defined as `page == "Cancellation Confirmation"`. Unlike inactivity timeouts (which require arbitrary inactivity windows), cancellation confirmation is a definitive, ground-truth user exit event. |
| **Feature Window ($N = 7$ Days)** | [`src/features.py`](../src/features.py#L65-L85) in `extract_leakage_safe_features()` | Strictly bounds input data to the first 7 days ($t_0 \le ts \le t_0 + 7\text{d}$). Captures a full weekly cycle of user routine while leaving adequate forward time to observe churn events. |
| **Handling Early Churners** | [`src/features.py`](../src/features.py#L105-L165) and [`src/survival_targets.py`](../src/survival_targets.py#L80-L105) | Early quitters (< 7 days) are retained by computing active-span daily rates ($\text{count} / \text{active\_days}$). This retains all 11 early churners (saving 21% of positive cases) without survivorship bias. |
| **Split Strategy** | [`src/generate_predictive_models.py`](../src/generate_predictive_models.py#L35-L45) | Split strictly by user (`168` train / `57` test), stratified on `event` (`test_size=0.25, stratify=df['event']`). Preserves the 23.1% churn rate in both subsets and guarantees zero user overlap. |

---

## 2. Statistical Concepts in Plain English (2–4 Lines Each)

- **Right-Censoring:** Occurs when a user remains active when the study period ends. Rather than assuming they will never churn or dropping them, survival models incorporate the fact that they survived *at least* until their last observed timestamp ($T > C$).
- **Kaplan-Meier (KM) Estimator:** A non-parametric step-function $\hat{S}(t) = \prod_{t_i \le t} (1 - d_i/n_i)$ that calculates cumulative survival probability over time. It continuously adjusts the denominator $n_i$ to include only users still at risk at each failure time $t_i$.
- **Cox Proportional Hazards & Hazard Ratio ($HR = e^\beta$):** A semi-parametric regression model $h(t|X) = h_0(t) \exp(\beta^T X)$. The Hazard Ratio indicates the multiplicative change in instantaneous churn risk per unit change in a feature ($HR > 1.0$ increases churn risk; $HR < 1.0$ is protective).
- **Proportional Hazards Assumption & Applied Remedy:** Assumes the hazard ratio between individuals is constant across time. When the raw tracking artifact `window_days_active` was included, it caused complete separation; removing this non-behavioral artifact restored proportionality across all covariates ($p > 0.05$ via Schoenfeld tests).
- **Concordance Index (C-Index):** Evaluates rank discrimination for survival models handling censoring. It measures the fraction of patient/user pairs where the individual predicted to fail sooner actually failed sooner ($0.5$ = random guess, $1.0$ = perfect ranking).
- **Integrated Brier Score (IBS):** Measures probabilistic calibration across the survival timeline. It integrates the squared difference between predicted survival probabilities $\hat{S}(t)$ and actual binary survival outcomes, weighted by inverse probability of censoring ($0.0$ = perfect calibration).
- **Time-Dependent Dynamic AUC:** Evaluates how well a model discriminates between users who churn before time $t$ versus those who survive past time $t$. Unlike static ROC-AUC, dynamic AUC quantifies discrimination across varying operational horizons (e.g., 30d vs. 60d vs. 90d).
- **Survival Calibration:** Evaluates whether predicted survival probabilities match observed survival frequencies. Grouping users into predicted risk quantiles at a reference horizon (e.g., Day 60) confirms that a predicted 80% survival rate aligns with an 80% observed cohort retention rate.

---

## 3. 10 Likely Interview Questions (With Verified Project Metrics)

1. **Why didn't you use standard binary classification (e.g. churn in 30 days)?**  
   *Answer:* Binary classification discards right-censored users who were observed for less than 30 days, creating severe survivorship bias. In our dataset of 225 users, survival analysis utilized 100% of the cohort by modeling the continuous time-to-event curve past our 188.3-day platform median.
2. **What was your best-performing model, and what were its exact metrics?**  
   *Answer:* Random Survival Forest (RSF) achieved the highest test discrimination with a **C-index of 0.6965** and an **Integrated Brier Score of 0.1053**, outperforming regularized Cox PH (**0.6884**) and Gradient Boosted Survival (**0.6640**).
3. **How did you mathematically prove your pipeline has zero target leakage?**  
   *Answer:* We implemented an event-mutation unit test in [`tests/test_features_leakage.py`](../tests/test_features_leakage.py). In our audit, intentionally injecting post-cutoff events immediately raised an `AssertionError` in `sessions_per_day`, confirming future events cannot influence early features.
4. **What were the top behavioral drivers of user churn?**  
   *Answer:* In our Cox model, negative feedback was the primary friction driver: each additional `thumbs_down_per_day` increased instantaneous churn hazard by **10.4% ($HR = 1.10, p = 0.051$)**, whereas `daily_listening_hours` was the primary protective habituation driver.
5. **What did your survival analysis reveal about the timing of churn?**  
   *Answer:* By plotting smoothed hazard rates $\lambda(t)$, we discovered an operational **Danger Window between Days 15 and 70** where daily hazard accelerates by 3.8x before plateauing into a low-risk loyalty tier after Day 75.
6. **How did subscription tier affect retention?**  
   *Answer:* In unadjusted univariate testing, Free tier churn was 26.25% versus 21.38% for Paid. At a 120-day horizon, Restricted Mean Survival Time (RMST) showed Free users average **102.1 days** of expected lifetime versus **103.0 days** for Paid users.
7. **What did your Log-Rank tests demonstrate?**  
   *Answer:* Early listening volume was a statistically significant survival differentiator (**Log-Rank stat = 10.86, $p = 0.0010$**), whereas static device OS ($p = 0.81$) and baseline tier ($p = 0.86$) showed no standalone significance without controlling for consumption volume.
8. **Why did Random Survival Forest outperform linear Cox Proportional Hazards?**  
   *Answer:* Cox PH assumes linear, additive log-hazards ($\beta^T X$). RSF captured non-linear thresholds—such as users with high listening hours who could tolerate occasional ad rolls, versus low-engagement users who churned immediately upon ad exposure.
9. **How did your simulated game experiment validate your modeling?**  
   *Answer:* In [`src/simulate.py`](../src/simulate.py), we generated 1,500 synthetic players using a Cox-Weibull inverse CDF process with known planted coefficients. Our model successfully recovered all planted parameters within empirical 95% confidence intervals (e.g., planted $\beta = -0.30$, estimated $\hat{\beta} = -0.303$).
10. **Can you claim that reducing thumbs-down will causally increase retention?**  
    *Answer:* No. Our what-if simulation (projecting a +0.4% to +1.2% retention gain from a 50% thumbs-down reduction) is an associative response-surface projection. Real-world business interventions must be tested via randomized A/B experiments.

---

## 4. Five Known Weaknesses & How to Honestly Discuss Them

1. **Small Cohort Size ($N = 225$ Users):**  
   *Discussion:* While 286K event logs provide granular clickstream resolution, they originate from 225 unique users (52 churn events). I would acknowledge that larger production datasets (100K+ users) are needed to detect subtle sub-segment interactions and avoid small-sample variance.
2. **Observational / Non-Causal What-If Projections:**  
   *Discussion:* Machine learning models learn correlations, not causal graphs. I explicitly frame our what-if simulations as exploratory scenario modeling, explaining that confounding factors (e.g., user musical taste) require A/B testing before allocating product engineering resources.
3. **Music Streaming as a Proxy for Gaming Workloads:**  
   *Discussion:* While survival principles (right-censoring, hazard acceleration, friction) apply directly to gaming, gaming incorporates matchmaking ratings (MMR), social guilds, and progression economies that are not present in music logs.
4. **Static Time-Invariant Feature Window:**  
   *Discussion:* Our models compress the first 7 days into static baseline features. A more complex production system could leverage **time-varying Cox models** or recurrent survival networks (e.g., Dynamic-DeepHit) to update hazard estimates dynamically at every session.
5. **Study Window Administrative Truncation:**  
   *Discussion:* The 63-day calendar window truncates long-term observation. Consequently, our platform median survival (188.3 days) relies on parametric/semi-parametric extrapolation of the tail hazard rather than direct empirical observation.

---

## 5. Five "Change-It-Yourself" Experiments

Want to modify the project and inspect the impact? Try these 5 targeted experiments:

1. **Change the Observation Window ($N = 7$ to $14$ Days):**
   - *File:* [`src/features.py`](../src/features.py#L45)
   - *Edit:* In `extract_leakage_safe_features(window_days=7.0)`, change default `window_days=14.0`.
   - *Inspect:* How does capturing 2 weeks of behavior affect test C-index and early churner counts?
2. **Tune the Cox PH Regularization Penalizer:**
   - *File:* [`src/models.py`](../src/models.py#L21)
   - *Edit:* In `train_cox_ph_model(penalizer=0.1)`, test `penalizer=0.01` (lower shrinkage) vs `penalizer=1.0` (heavier shrinkage).
   - *Inspect:* Observe the stability of coefficient standard errors in `cph.summary`.
3. **Exclude Early Churners (< 7 Days) Instead of Retaining Them:**
   - *File:* [`src/survival_targets.py`](../src/survival_targets.py#L35)
   - *Edit:* In `compute_survival_targets(early_churn_strategy="include")`, switch to `early_churn_strategy="exclude"`.
   - *Inspect:* Notice how sample size drops from 225 to 214 and churn events drop from 52 to 41.
4. **Switch Survival Baseline to First Event (Instead of Registration):**
   - *File:* [`src/survival_targets.py`](../src/survival_targets.py#L34)
   - *Edit:* In `compute_survival_targets(start_col="registration")`, switch to `start_col="first_event"`.
   - *Inspect:* Observe how median survival shifts from 188.3 days to 49.8 days (measuring study log tenure vs account age).
5. **Increase Tree Depth & Estimators in Random Survival Forest:**
   - *File:* [`src/models.py`](../src/models.py#L50)
   - *Edit:* In `train_random_survival_forest()`, change `n_estimators=100` to `n_estimators=250` and `min_samples_leaf=2`.
   - *Inspect:* Check whether deeper trees improve or overfit the test C-index.
