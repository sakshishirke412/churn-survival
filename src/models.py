"""Model training and persistence module for survival analysis."""

import pickle

import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest


def train_cox_ph_model(
    df: pd.DataFrame,
    duration_col: str = "duration",
    event_col: str = "event",
    penalizer: float = 0.1,
    drop_cols: list[str] | None = None
) -> tuple[CoxPHFitter, pd.DataFrame, pd.DataFrame]:
    """Train a regularized Cox Proportional Hazards model."""
    if drop_cols is None:
        drop_cols = ["userId", "window_days_active"]
        
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(X, duration_col=duration_col, event_col=event_col)
    
    summary = cph.summary.copy()
    summary["hazard_ratio"] = summary["exp(coef)"]
    summary["hr_lower_95"] = summary["exp(coef) lower 95%"]
    summary["hr_upper_95"] = summary["exp(coef) upper 95%"]
    
    ph_test = proportional_hazard_test(cph, X, time_transform="rank")
    return cph, summary, ph_test.summary


def train_random_survival_forest(
    X_train: pd.DataFrame,
    y_train_surv: np.ndarray,
    n_estimators: int = 100,
    random_state: int = 42
) -> RandomSurvivalForest:
    """Train Random Survival Forest model."""
    rsf = RandomSurvivalForest(
        n_estimators=n_estimators,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=1
    )
    rsf.fit(X_train, y_train_surv)
    return rsf


def train_gradient_boosted_survival(
    X_train: pd.DataFrame,
    y_train_surv: np.ndarray,
    n_estimators: int = 100,
    learning_rate: float = 0.05,
    random_state: int = 42
) -> GradientBoostingSurvivalAnalysis:
    """Train Gradient Boosted Survival Analysis model."""
    gbs = GradientBoostingSurvivalAnalysis(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=2,
        random_state=random_state
    )
    gbs.fit(X_train, y_train_surv)
    return gbs


def train_xgboost_binary_baseline(
    X_train: pd.DataFrame,
    y_train_binary: pd.Series,
    random_state: int = 42
) -> xgb.XGBClassifier:
    """Train binary XGBoost baseline classifier."""
    model = xgb.XGBClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.05,
        random_state=random_state,
        eval_metric="logloss"
    )
    model.fit(X_train, y_train_binary)
    return model


def save_model(model: object, filepath: str) -> None:
    """Serialize model object to disk."""
    with open(filepath, "wb") as f:
        pickle.dump(model, f)


def load_model(filepath: str) -> object:
    """Load serialized model object from disk."""
    with open(filepath, "rb") as f:
        return pickle.load(f)

