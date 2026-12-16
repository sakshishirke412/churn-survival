# 🎓 Survival Analysis of User Churn: Career & Interview Guide

This guide contains portfolio resume bullets, a 1-minute elevator pitch, and 10 technical interview Q&As with crisp 2–4 line explanations tailored for Data Science, Machine Learning, and Product Analytics internships/roles.

---

## 📄 Resume Bullet Points (Real Metrics)

- **Engineered an end-to-end survival analysis pipeline** on 286K event logs (225 users, 63-day window) to model continuous user time-to-churn, correctly incorporating right-censored data (76.9% censored) to eliminate survivorship and attrition bias.
- **Architected a leakage-free 7-day feature extraction pipeline** generating 28 behavioral, rate-normalized, and friction metrics; authored unit tests with post-cutoff event mutation assertions proving zero future leakage.
- **Trained and benchmarked multi-model survival architectures** (Regularized Cox PH, Random Survival Forest, Gradient Boosted Survival) against an XGBoost binary baseline, achieving top test **Concordance Index of 0.6965** and an **Integrated Brier Score of 0.1053** with Random Survival Forest.
- **Discovered an operational churn danger window (Days 15–70)** using smoothed hazard curves $\lambda(t)$ and conducted counterfactual simulations demonstrating an associative **+0.4% to +1.2% retention uplift** from algorithmic friction reduction.
- **Built and deployed an interactive 3-page Streamlit dashboard** featuring dynamic Kaplan-Meier curves with real-time Log-Rank testing, live player risk scoring (30d/60d/90d horizons), and automated retention playbooks.
- **Authored a parametric Cox-Weibull game telemetry simulator** (`src/simulate.py`) with planted hazard effects, mathematically verifying parameter recovery within 95% confidence intervals.

---

## 🎙️ 1-Minute Project Pitch (Elevator Pitch)

> *"In my project 'When Will Players Quit?', I tackled user churn using survival analysis rather than naive binary classification. Traditional classification ignores time and treats users who haven't quit yet as either never churning or drops them, introducing severe survivorship bias.*
> 
> *Using 286,000 telemetry event logs from Sparkify, I extracted 28 leakage-safe behavioral features from each user's first 7 days, including content consumption velocity and negative feedback friction. I benchmarked regularized Cox Proportional Hazards, Gradient Boosted Survival, and Random Survival Forests against an XGBoost binary baseline. The Random Survival Forest achieved the highest test Concordance Index of 0.6965 and an Integrated Brier Score of 0.1053, effectively capturing non-linear interactions between heavy usage and recommendation friction.*
> 
> *Analytically, I discovered that user hazard accelerates sharply between Days 15 and 70 before plateauing for loyal users. I translated these findings into an interactive 3-page Streamlit application that provides live individual survival curves, multi-horizon churn risk scores, and targeted retention playbooks."*

---

## 💡 Top 10 Interview Questions & Answers

### Q1: Why use survival analysis instead of standard binary classification for user churn?
**Answer:** Binary classification ("churned within 30 days: Yes/No") requires an arbitrary cutoff and discards right-censored users who were observed for less than 30 days, introducing survivorship bias. Survival analysis models the continuous time-to-event function $S(t) = P(T > t)$, answering *when* an event will happen and utilizing partial tenure data from all users.

### Q2: What is right-censoring, and how do survival models handle it mathematically?
**Answer:** Right-censoring occurs when a user has not experienced the churn event by the end of the study observation window ($T > C$). Rather than dropping them or assuming they never quit, survival likelihoods incorporate them via the survival function $S(C_i)$, acknowledging they survived *at least* until time $C_i$ without fabricating future outcomes.

### Q3: How did you ensure zero target leakage in your feature pipeline?
**Answer:** Features were strictly computed over a closed window: the user's first 7 days ($t \le T_{\text{cutoff}}$). To prevent leakage and survivorship bias, early quitters (< 7 days) were retained using active-span rate normalization, and a dedicated unit test proved that injecting or mutating events after Day 7 produces zero change in computed feature values.

### Q4: What is the Hazard Ratio ($HR = e^\beta$), and how do you interpret it?
**Answer:** The Hazard Ratio represents the multiplicative change in instantaneous churn risk per unit increase in a covariate. An $HR > 1.0$ indicates an increased risk of churn (e.g., each additional thumbs down per day increased hazard by 10.4%, $HR = 1.10$), while an $HR < 1.0$ indicates a protective factor buffering retention.

### Q5: What is the Proportional Hazards assumption, and how did you diagnose/remedy it?
**Answer:** The proportional hazards assumption states that the hazard ratio comparing any two individuals is constant over time ($h(t|X) = h_0(t) e^{\beta X}$). I tested this using Schoenfeld scaled residuals; removing the non-behavioral tracking artifact `window_days_active` (which caused artificial separation) resolved convergence issues, ensuring all remaining covariates cleanly satisfied proportionality ($p > 0.05$).

### Q6: What is the Concordance Index (C-index), and why is it preferred over ROC-AUC?
**Answer:** The Concordance Index measures the proportion of comparable pairs where the model correctly predicts that the individual who experienced the event earlier had a higher predicted risk score. Unlike standard ROC-AUC, C-index explicitly handles censored pairs by evaluating only pairs where order of failure is unambiguously known.

### Q7: What is the Integrated Brier Score (IBS)?
**Answer:** The Brier score measures the mean squared difference between predicted survival probability $\hat{S}(t)$ and actual binary survival status at time $t$. The Integrated Brier Score (IBS) integrates this error across the entire survival timeline weighted by inverse probability of censoring, evaluating overall probabilistic calibration.

### Q8: Why did Random Survival Forest outperform the Cox Proportional Hazards model?
**Answer:** The regularized Cox model assumes a linear log-hazard relationship with additive effects ($\beta^T X$). The Random Survival Forest captured non-linear thresholds and interaction effects—such as users with high listening hours who can tolerate moderate ad friction versus low-engagement users who churn immediately after seeing ads.

### Q9: What is Restricted Mean Survival Time (RMST), and why is it useful in business?
**Answer:** RMST is the area under the Kaplan-Meier curve up to a defined operational horizon $L$: $\text{RMST}(L) = \int_0^L S(t) dt$. Unlike median survival (which is often undefined when churn remains below 50%), RMST produces an intuitive, business-ready metric: expected days of active platform tenure within the first $L$ days.

### Q10: How do you differentiate between model-based what-if scenarios and causal claims?
**Answer:** A predictive model captures observational associations, meaning changing a feature value in a trained model merely traverses the statistical response surface. It does not account for unobserved confounding, feedback loops, or intervention compliance; true causal impact requires a randomized controlled A/B experiment.
