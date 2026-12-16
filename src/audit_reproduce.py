"""End-to-end audit script: Re-runs pipeline on full data and 20% sample to verify claimed metrics."""

import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.utils import restricted_mean_survival_time
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sksurv.metrics import integrated_brier_score
from sksurv.util import Surv

from src.features import extract_leakage_safe_features, postprocess_features
from src.models import (
    train_cox_ph_model,
    train_gradient_boosted_survival,
    train_random_survival_forest,
    train_xgboost_binary_baseline,
)
from src.survival_targets import (
    clean_sparkify_data,
    compute_survival_targets,
    get_survival_summary_stats,
)

# 1. Full Pipeline Run
df_raw = pd.read_json('data/raw/mini_sparkify_event_data.json', lines=True)
df_clean = clean_sparkify_data(df_raw)
targets = compute_survival_targets(df_clean, start_col='registration', early_churn_strategy='include', feature_window_days=7.0)
stats = get_survival_summary_stats(targets)

raw_feat = extract_leakage_safe_features(df_clean, targets, window_days=7.0)
final_feat, corr_mat, dropped = postprocess_features(raw_feat, collinearity_threshold=0.85)

drop_cols = ['userId', 'window_days_active']
features = [c for c in final_feat.columns if c not in drop_cols + ['duration', 'event']]
train_df, test_df = train_test_split(final_feat, test_size=0.25, stratify=final_feat['event'], random_state=42)

X_train, X_test = train_df[features], test_df[features]
y_train_s = Surv.from_arrays(train_df['event'].astype(bool), train_df['duration'])
y_test_s = Surv.from_arrays(test_df['event'].astype(bool), test_df['duration'])

# Train models
cph, _, _ = train_cox_ph_model(train_df, drop_cols=['userId', 'window_days_active'], penalizer=0.1)
cph_c = cph.score(test_df[features + ['duration', 'event']], scoring_method='concordance_index')

rsf = train_random_survival_forest(X_train, y_train_s, n_estimators=100, random_state=42)
rsf_c = rsf.score(X_test, y_test_s)

gbs = train_gradient_boosted_survival(X_train, y_train_s, n_estimators=100, random_state=42)
gbs_c = gbs.score(X_test, y_test_s)

y_train_30d = ((train_df['duration'] <= 30) & (train_df['event'] == 1)).astype(int)
y_test_30d = ((test_df['duration'] <= 30) & (test_df['event'] == 1)).astype(int)
xgb_clf = train_xgboost_binary_baseline(X_train, y_train_30d, random_state=42)
xgb_auc = roc_auc_score(y_test_30d, xgb_clf.predict_proba(X_test)[:, 1])

eval_times = np.quantile(test_df['duration'][test_df['event'] == 1], np.linspace(0.15, 0.85, 8))
rsf_preds = np.vstack([fn(eval_times) for fn in rsf.predict_survival_function(X_test)])
rsf_ibs = integrated_brier_score(y_train_s, y_test_s, rsf_preds, eval_times)

# KM & RMST
km_all = KaplanMeierFitter().fit(final_feat['duration'], final_feat['event'])
med_surv = km_all.median_survival_time_

km_free = KaplanMeierFitter().fit(final_feat['duration'][final_feat['is_paid'] == 0], final_feat['event'][final_feat['is_paid'] == 0])
km_paid = KaplanMeierFitter().fit(final_feat['duration'][final_feat['is_paid'] == 1], final_feat['event'][final_feat['is_paid'] == 1])
rmst_free = restricted_mean_survival_time(km_free, t=120.0)
rmst_paid = restricted_mean_survival_time(km_paid, t=120.0)

# 2. 20% User Sample Run
np.random.seed(42)
sample_users = np.random.choice(df_clean['userId'].unique(), size=int(0.20 * df_clean['userId'].nunique()), replace=False)
df_clean_sample = df_clean[df_clean['userId'].isin(sample_users)].copy()
targets_sample = compute_survival_targets(df_clean_sample, start_col='registration', early_churn_strategy='include', feature_window_days=7.0)
stats_sample = get_survival_summary_stats(targets_sample)

print('=== AUDIT RESULTS: CLAIMED VS REPRODUCED ===')
audit_table = [
    {'Metric': 'Total Valid Users', 'Claimed': '225', 'Reproduced': f'{stats["total_users"]}', 'Match': stats['total_users'] == 225},
    {'Metric': 'Churn Events', 'Claimed': '52', 'Reproduced': f'{stats["churn_count"]}', 'Match': stats['churn_count'] == 52},
    {'Metric': 'Churn Rate', 'Claimed': '23.11%', 'Reproduced': f'{stats["churn_rate"]*100:.2f}%', 'Match': abs(stats['churn_rate'] - 0.2311) < 0.001},
    {'Metric': 'Median Survival Time', 'Claimed': '188.3 days', 'Reproduced': f'{med_surv:.1f} days', 'Match': abs(med_surv - 188.3) < 0.1},
    {'Metric': 'RSF Test C-Index', 'Claimed': '0.6965', 'Reproduced': f'{rsf_c:.4f}', 'Match': abs(rsf_c - 0.6965) < 0.0001},
    {'Metric': 'Cox PH Test C-Index', 'Claimed': '0.6884', 'Reproduced': f'{cph_c:.4f}', 'Match': abs(cph_c - 0.6884) < 0.0001},
    {'Metric': 'GBS Test C-Index', 'Claimed': '0.6640', 'Reproduced': f'{gbs_c:.4f}', 'Match': abs(gbs_c - 0.6640) < 0.0001},
    {'Metric': 'XGBoost 30d Test AUC', 'Claimed': '0.6818', 'Reproduced': f'{xgb_auc:.4f}', 'Match': abs(xgb_auc - 0.6818) < 0.0001},
    {'Metric': 'RSF Integrated Brier Score', 'Claimed': '0.1053', 'Reproduced': f'{rsf_ibs:.4f}', 'Match': abs(rsf_ibs - 0.1053) < 0.0001},
    {'Metric': 'RMST Free Tier (@ 120d)', 'Claimed': '102.1 days', 'Reproduced': f'{rmst_free:.1f} days', 'Match': abs(rmst_free - 102.1) < 0.1},
    {'Metric': 'RMST Paid Tier (@ 120d)', 'Claimed': '103.0 days', 'Reproduced': f'{rmst_paid:.1f} days', 'Match': abs(rmst_paid - 103.0) < 0.1},
]
audit_df = pd.DataFrame(audit_table)
print(audit_df.to_string(index=False))

print('\n=== 20% SAMPLE RUN STATS (45 USERS) ===')
sample_table = [
    {'Metric': 'Sample Users', 'Value': f'{stats_sample["total_users"]}'},
    {'Metric': 'Sample Churned Count', 'Value': f'{stats_sample["churn_count"]}'},
    {'Metric': 'Sample Churn Rate', 'Value': f'{stats_sample["churn_rate"]*100:.1f}%'},
    {'Metric': 'Sample Censored Count', 'Value': f'{stats_sample["censored_count"]}'},
    {'Metric': 'Sample Median Duration', 'Value': f'{stats_sample["median_duration"]:.1f} days'}
]
print(pd.DataFrame(sample_table).to_string(index=False))
