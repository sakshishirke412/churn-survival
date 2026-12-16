"""Synthetic game telemetry simulator with planted hazard effects.

Simulates player survival times from known ground-truth Cox proportional hazards
coefficients to verify that statistical models (Cox PH, RSF) accurately recover
underlying parameters.
"""

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter


def simulate_game_churn_data(
    n_players: int = 1000,
    lambda_baseline: float = 0.01,
    alpha_weibull: float = 1.0,
    censor_max_days: float = 90.0,
    seed: int = 42
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Simulate synthetic player data using a Cox-Weibull data generation process.
    
    Generates covariates:
    - match_losses_per_day ~ Exp(0.8) (friction driver, planted beta > 0)
    - daily_play_hours ~ Gamma(2, 1) (engagement driver, planted beta < 0)
    - is_premium ~ Bernoulli(0.3) (protective tier, planted beta < 0)
    
    True duration T is simulated via:
    T = (-log(U) / (lambda_baseline * exp(X @ beta))) ** (1 / alpha_weibull)
    
    Returns:
    --------
    df : pd.DataFrame
        Simulated player cohort with [duration, event, match_losses_per_day, daily_play_hours, is_premium].
    true_betas : dict
        Planted ground-truth regression coefficients.
    """
    rng = np.random.default_rng(seed)
    
    # 1. Generate player covariates
    match_losses = rng.exponential(scale=1.2, size=n_players)
    play_hours = rng.gamma(shape=2.5, scale=1.0, size=n_players)
    is_premium = rng.binomial(n=1, p=0.35, size=n_players)
    
    # 2. Planted ground-truth coefficients
    true_betas = {
        "match_losses_per_day": 0.45,   # Increased hazard per loss (HR ~ 1.57)
        "daily_play_hours": -0.30,       # Protective effect per hour (HR ~ 0.74)
        "is_premium": -0.50              # Protective subscription (HR ~ 0.61)
    }
    
    X_matrix = np.column_stack([match_losses, play_hours, is_premium])
    beta_vec = np.array([
        true_betas["match_losses_per_day"],
        true_betas["daily_play_hours"],
        true_betas["is_premium"]
    ])
    
    # Linear predictor: eta = X @ beta
    eta = X_matrix @ beta_vec
    
    # 3. Simulate true event times T via inverse CDF
    # T = (-log(U) / (lambda * exp(eta))) ** (1 / alpha)
    u = rng.uniform(0.0001, 0.9999, size=n_players)
    true_event_times = (-np.log(u) / (lambda_baseline * np.exp(eta))) ** (1.0 / alpha_weibull)
    
    # 4. Simulate right-censoring times C (administrative study cutoff)
    censoring_times = rng.uniform(censor_max_days * 0.4, censor_max_days, size=n_players)
    
    # 5. Observed duration and binary event indicator
    observed_duration = np.minimum(true_event_times, censoring_times)
    event_observed = (true_event_times <= censoring_times).astype(int)
    
    df = pd.DataFrame({
        "playerId": [f"player_{i:04d}" for i in range(n_players)],
        "duration": np.maximum(0.1, observed_duration),
        "event": event_observed,
        "match_losses_per_day": match_losses,
        "daily_play_hours": play_hours,
        "is_premium": is_premium
    })
    
    return df, true_betas


def verify_coefficient_recovery(
    df: pd.DataFrame,
    true_betas: dict[str, float],
    penalizer: float = 0.001
) -> pd.DataFrame:
    """Fit Cox PH model and check whether estimated coefficients match planted values."""
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(
        df.drop(columns=["playerId"]),
        duration_col="duration",
        event_col="event"
    )
    
    summary = cph.summary
    results = []
    for col, true_val in true_betas.items():
        est_val = summary.loc[col, "coef"]
        ci_lower = summary.loc[col, "coef lower 95%"]
        ci_upper = summary.loc[col, "coef upper 95%"]
        recovered = (ci_lower <= true_val <= ci_upper)
        abs_error = abs(est_val - true_val)
        
        results.append({
            "feature": col,
            "planted_beta": true_val,
            "estimated_beta": est_val,
            "ci_lower_95": ci_lower,
            "ci_upper_95": ci_upper,
            "abs_error": abs_error,
            "within_95_ci": recovered
        })
        
    return pd.DataFrame(results), cph
