"""Evaluation module for survival and classification models."""

import numpy as np
import pandas as pd
from sksurv.metrics import cumulative_dynamic_auc, integrated_brier_score


def evaluate_survival_model(
    model: object,
    X_train: pd.DataFrame,
    y_train_surv: np.ndarray,
    X_test: pd.DataFrame,
    y_test_surv: np.ndarray,
    eval_times: np.ndarray | None = None
) -> dict[str, float]:
    """Calculate C-index and Integrated Brier Score for a fitted sksurv model."""
    # Concordance index
    c_index = float(model.score(X_test, y_test_surv))
    
    # Times for Integrated Brier Score
    if eval_times is None:
        event_times = y_test_surv["duration"][y_test_surv["event"]]
        eval_times = np.quantile(event_times, np.linspace(0.1, 0.9, 10))
        
    surv_funcs = model.predict_survival_function(X_test)
    preds = np.vstack([fn(eval_times) for fn in surv_funcs])
    
    ibs = float(integrated_brier_score(y_train_surv, y_test_surv, preds, eval_times))
    
    return {
        "concordance_index": c_index,
        "integrated_brier_score": ibs
    }


def compute_time_dependent_auc(
    model: object,
    y_train_surv: np.ndarray,
    X_test: pd.DataFrame,
    y_test_surv: np.ndarray,
    eval_times: np.ndarray
) -> tuple[np.ndarray, float]:
    """Compute cumulative dynamic AUC across specific evaluation times."""
    risk_scores = model.predict(X_test)
    auc_scores, mean_auc = cumulative_dynamic_auc(
        y_train_surv, y_test_surv, risk_scores, eval_times
    )
    return auc_scores, float(mean_auc)
