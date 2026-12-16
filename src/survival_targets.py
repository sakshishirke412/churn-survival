"""Survival targets module for Sparkify user churn.

Constructs time-to-event (duration) and event indicator (churned vs censored),
handling right-censoring correctly for survival analysis.
"""

from typing import Any, Literal

import numpy as np
import pandas as pd


def clean_sparkify_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Sparkify event logs.
    
    1. Filter out empty or whitespace-only user IDs (guest/logged-out visitors).
    2. Convert millisecond epoch timestamps (ts, registration) to UTC datetime.
    3. Remove duplicate log rows if present.
    """
    cleaned = df.copy()
    
    # Drop rows where userId is null, empty string, or whitespace
    cleaned = cleaned[cleaned["userId"].notnull()].copy()
    cleaned = cleaned[cleaned["userId"].astype(str).str.strip() != ""].copy()
    
    # Parse timestamps
    cleaned["ts"] = pd.to_datetime(cleaned["ts"], unit="ms")
    if "registration" in cleaned.columns:
        cleaned["registration"] = pd.to_datetime(cleaned["registration"], unit="ms")
        
    # Deduplicate
    cleaned = cleaned.drop_duplicates()
    
    return cleaned


def compute_survival_targets(
    df: pd.DataFrame,
    start_col: Literal["registration", "first_event"] = "registration",
    early_churn_strategy: Literal["exclude", "include", "flag"] = "include",
    feature_window_days: float = 7.0,
    study_end_mode: Literal["last_event", "global_max"] = "last_event"
) -> pd.DataFrame:
    """Compute survival targets (duration and event) per user.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned Sparkify event DataFrame.
    start_col : str
        Base timestamp for time t=0 ('registration' for total tenure, or 'first_event' for log window).
    early_churn_strategy : str
        'exclude': exclude users who churned within feature_window_days.
        'include': keep all users; flags early churners in 'is_early_churn'.
        'flag': keep all users and set early churn indicator column.
    feature_window_days : float
        Length of feature observation window in days (default: 7.0).
    study_end_mode : str
        'last_event': end of user observation is user's last event timestamp.
        'global_max': end of observation for censored users is the study cut-off date.
        
    Returns:
    --------
    pd.DataFrame
        User-level table with columns:
        [userId, start_time, churn_time, last_event, observation_end, duration, event, is_early_churn]
    """
    global_max_ts = df["ts"].max()
    
    # Aggregate per user
    user_agg = df.groupby("userId").agg(
        reg=("registration", "first"),
        first_event=("ts", "min"),
        last_event=("ts", "max")
    ).reset_index()
    
    # Determine churn timestamp (page == 'Cancellation Confirmation')
    churn_events = (
        df[df["page"] == "Cancellation Confirmation"]
        .groupby("userId")["ts"]
        .min()
        .reset_index()
        .rename(columns={"ts": "churn_time"})
    )
    
    targets = user_agg.merge(churn_events, on="userId", how="left")
    
    # Define start_time
    if start_col == "registration":
        # Fall back to first_event if registration is missing
        targets["start_time"] = targets["reg"].combine_first(targets["first_event"])
    else:
        targets["start_time"] = targets["first_event"]
        
    # Define event: 1 = churned, 0 = censored
    targets["event"] = targets["churn_time"].notnull().astype(int)
    
    # Define observation_end
    if study_end_mode == "last_event":
        targets["observation_end"] = np.where(
            targets["event"] == 1,
            targets["churn_time"],
            targets["last_event"]
        )
    else:
        targets["observation_end"] = np.where(
            targets["event"] == 1,
            targets["churn_time"],
            global_max_ts
        )
        
    # Ensure datetime dtype
    targets["observation_end"] = pd.to_datetime(targets["observation_end"])
    targets["start_time"] = pd.to_datetime(targets["start_time"])
    
    # Calculate duration in fractional days
    duration_days = (targets["observation_end"] - targets["start_time"]).dt.total_seconds() / 86400.0
    # Avoid negative/zero duration due to clock discrepancies: minimum floor of 0.001 days (~1.4 mins)
    targets["duration"] = np.maximum(duration_days, 0.001)
    
    # Identify early churners: churned before feature_window_days from start_time
    # or from first_event (activity window)
    first_event_duration = (targets["observation_end"] - targets["first_event"]).dt.total_seconds() / 86400.0
    targets["is_early_churn"] = (targets["event"] == 1) & (first_event_duration < feature_window_days)
    
    if early_churn_strategy == "exclude":
        targets = targets[~targets["is_early_churn"]].reset_index(drop=True)
    else:
        targets = targets.reset_index(drop=True)
        
    cols = [
        "userId", "start_time", "churn_time", "last_event", 
        "observation_end", "duration", "event", "is_early_churn"
    ]
    return targets[cols]


def get_survival_summary_stats(targets_df: pd.DataFrame) -> dict[str, Any]:
    """Calculate core survival metrics from targets table."""
    total_users = len(targets_df)
    churn_count = int(targets_df["event"].sum())
    censored_count = total_users - churn_count
    
    churn_rate = (churn_count / total_users) if total_users > 0 else 0.0
    censoring_rate = (censored_count / total_users) if total_users > 0 else 0.0
    median_duration = float(targets_df["duration"].median()) if total_users > 0 else 0.0
    
    return {
        "total_users": total_users,
        "churn_count": churn_count,
        "censored_count": censored_count,
        "churn_rate": churn_rate,
        "censoring_rate": censoring_rate,
        "median_duration": median_duration,
        "median_duration_churned": float(targets_df[targets_df["event"] == 1]["duration"].median()) if churn_count > 0 else 0.0,
        "median_duration_censored": float(targets_df[targets_df["event"] == 0]["duration"].median()) if censored_count > 0 else 0.0,
    }
