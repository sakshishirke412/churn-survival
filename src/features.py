"""Feature engineering module for Sparkify survival analysis.

Extracts leakage-safe behavioral and demographic features restricted strictly
to the first N days of user activity.
"""

import numpy as np
import pandas as pd


def parse_user_agent(ua_str: str | None) -> dict[str, str]:
    """Extract OS and Browser from userAgent string."""
    if not ua_str or not isinstance(ua_str, str):
        return {"os": "Unknown", "browser": "Unknown"}
    
    ua = ua_str.lower()
    
    # OS detection
    if "windows" in ua:
        os_type = "Windows"
    elif "macintosh" in ua or "mac os" in ua:
        os_type = "Mac"
    elif "linux" in ua:
        os_type = "Linux"
    elif "iphone" in ua or "ipad" in ua:
        os_type = "iOS"
    else:
        os_type = "Other"
        
    # Browser detection
    if "chrome" in ua and "edg" not in ua and "opr" not in ua:
        browser = "Chrome"
    elif "firefox" in ua:
        browser = "Firefox"
    elif "safari" in ua and "chrome" not in ua:
        browser = "Safari"
    elif "edge" in ua or "edg" in ua:
        browser = "Edge"
    elif "msie" in ua or "trident" in ua:
        browser = "IE"
    else:
        browser = "Other"
        
    return {"os": os_type, "browser": browser}


def parse_state(loc_str: str | None) -> str:
    """Extract state code from location string (e.g. 'Bakersfield, CA' -> 'CA')."""
    if not loc_str or not isinstance(loc_str, str):
        return "Unknown"
    
    # Format typically: City, ST or City, ST-ST
    parts = loc_str.rsplit(",", 1)
    if len(parts) > 1:
        st = parts[1].strip()
        # Take primary state if multi-state (e.g., 'MA-NH' -> 'MA')
        return st.split("-")[0].strip()
    return "Unknown"


def extract_leakage_safe_features(
    df: pd.DataFrame,
    targets_df: pd.DataFrame,
    window_days: float = 7.0
) -> pd.DataFrame:
    """Extract user features strictly using events from the first N days of activity.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned Sparkify event DataFrame (with parsed ts).
    targets_df : pd.DataFrame
        Targets table with userId, first_event/start_time, churn_time, event, duration.
    window_days : float
        Observation window in days (default: 7.0).
        
    Returns:
    --------
    pd.DataFrame
        Feature matrix (one row per user) joined with duration and event.
    """
    # Build per-user window cutoff
    # t0 is user's first observed event
    user_first_event = df.groupby("userId")["ts"].min().rename("user_first_event")
    
    merged_targets = targets_df.set_index("userId")
    user_cutoffs = pd.DataFrame(index=merged_targets.index)
    user_cutoffs["t0"] = user_first_event
    user_cutoffs["window_end"] = user_cutoffs["t0"] + pd.to_timedelta(window_days, unit="D")
    
    # If user churned before window_end, cap cutoff at churn_time
    churn_time = merged_targets["churn_time"]
    user_cutoffs["cutoff"] = user_cutoffs["window_end"]
    has_churn = churn_time.notnull()
    user_cutoffs.loc[has_churn, "cutoff"] = np.minimum(
        user_cutoffs.loc[has_churn, "window_end"],
        churn_time[has_churn]
    )
    
    # Filter events: KEEP ONLY events where ts <= user cutoff
    events_with_cutoff = df.merge(
        user_cutoffs[["t0", "cutoff"]].reset_index(),
        on="userId",
        how="inner"
    )
    
    # Strict inequality check for zero leakage
    window_events = events_with_cutoff[
        (events_with_cutoff["ts"] >= events_with_cutoff["t0"]) &
        (events_with_cutoff["ts"] <= events_with_cutoff["cutoff"])
    ].copy()
    
    # Compute active window duration per user (in days)
    active_span_days = (
        (user_cutoffs["cutoff"] - user_cutoffs["t0"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.01) # minimum 0.01 day to avoid divide by zero
    
    # Feature aggregations per user
    records = []
    grouped = window_events.groupby("userId")
    
    # Midpoint per user for early-vs-late trend
    user_cutoffs["midpoint"] = user_cutoffs["t0"] + (user_cutoffs["cutoff"] - user_cutoffs["t0"]) / 2.0
    
    for user_id, user_meta in user_cutoffs.iterrows():
        span = active_span_days.loc[user_id]
        mid = user_meta["midpoint"]
        
        if user_id in grouped.groups:
            u_df = grouped.get_group(user_id)
            total_events = len(u_df)
            
            # Sessions
            sessions_count = u_df["sessionId"].nunique()
            sessions_per_day = sessions_count / span
            
            # Songs
            song_events = u_df[u_df["page"] == "NextSong"]
            songs_count = len(song_events)
            songs_per_session = songs_count / sessions_count if sessions_count > 0 else 0.0
            
            # Listening time
            listening_hours = (song_events["length"].sum() / 3600.0) if len(song_events) > 0 else 0.0
            daily_listening_hours = listening_hours / span
            
            # Active days
            active_days = u_df["ts"].dt.date.nunique()
            active_days_ratio = active_days / min(span, window_days)
            
            # Early vs late trend: (late_events - early_events) / (total_events)
            early_events = (u_df["ts"] < mid).sum()
            late_events = (u_df["ts"] >= mid).sum()
            activity_trend = (late_events - early_events) / (total_events + 1e-5)
            
            # Page interaction counts and rates per day
            pages = u_df["page"].value_counts()
            thumbs_up = pages.get("Thumbs Up", 0)
            thumbs_down = pages.get("Thumbs Down", 0)
            add_friend = pages.get("Add Friend", 0)
            add_playlist = pages.get("Add to Playlist", 0)
            roll_advert = pages.get("Roll Advert", 0)
            help_count = pages.get("Help", 0)
            error_count = pages.get("Error", 0)
            downgrade_count = pages.get("Downgrade", 0) + pages.get("Submit Downgrade", 0)
            
            # Distinct artists
            distinct_artists = song_events["artist"].nunique()
            
            # Categoricals (latest observed in window)
            last_row = u_df.sort_values("ts").iloc[-1]
            level = last_row.get("level", "free")
            gender = last_row.get("gender", "Unknown")
            ua = parse_user_agent(last_row.get("userAgent", ""))
            state = parse_state(last_row.get("location", ""))
            
        else:
            # User with no window events
            sessions_per_day = 0.0
            songs_per_session = 0.0
            daily_listening_hours = 0.0
            active_days = 0
            active_days_ratio = 0.0
            activity_trend = 0.0
            thumbs_up = thumbs_down = add_friend = add_playlist = 0
            roll_advert = help_count = error_count = downgrade_count = 0
            distinct_artists = 0
            level = "free"
            gender = "Unknown"
            ua = {"os": "Unknown", "browser": "Unknown"}
            state = "Unknown"
            
        records.append({
            "userId": user_id,
            "window_days_active": span,
            "sessions_per_day": sessions_per_day,
            "songs_per_session": songs_per_session,
            "daily_listening_hours": daily_listening_hours,
            "active_days": active_days,
            "active_days_ratio": min(1.0, active_days_ratio),
            "activity_trend": activity_trend,
            "thumbs_up_per_day": thumbs_up / span,
            "thumbs_down_per_day": thumbs_down / span,
            "add_friend_per_day": add_friend / span,
            "add_playlist_per_day": add_playlist / span,
            "roll_advert_per_day": roll_advert / span,
            "help_per_day": help_count / span,
            "error_per_day": error_count / span,
            "downgrade_per_day": downgrade_count / span,
            "distinct_artists_per_day": distinct_artists / span,
            "level": level,
            "gender": gender,
            "os": ua["os"],
            "browser": ua["browser"],
            "state": state
        })
        
    feat_df = pd.DataFrame(records)
    
    # Merge targets (duration, event)
    feat_df = feat_df.merge(
        merged_targets[["duration", "event"]].reset_index(),
        on="userId",
        how="inner"
    )
    return feat_df


def postprocess_features(
    df: pd.DataFrame,
    collinearity_threshold: float = 0.85
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Clean, encode categoricals, impute missing values, and handle multicollinearity.
    
    Returns:
    --------
    processed_df : pd.DataFrame
        Final numeric feature matrix ready for survival modeling.
    corr_matrix : pd.DataFrame
        Feature correlation matrix.
    dropped_cols : list
        Columns dropped due to multicollinearity.
    """
    processed = df.copy()
    
    # Handle top states (group rare states into 'Other')
    top_states = processed["state"].value_counts().head(5).index.tolist()
    processed["state_group"] = processed["state"].apply(lambda s: s if s in top_states else "Other")
    
    # Categorical binary/dummy encoding
    processed["is_paid"] = (processed["level"] == "paid").astype(int)
    processed["is_male"] = (processed["gender"] == "M").astype(int)
    
    # One-hot encode OS, Browser, State
    dummies = pd.get_dummies(
        processed[["os", "browser", "state_group"]],
        drop_first=True,
        dtype=int
    )
    
    # Combine
    ignore_cols = ["userId", "level", "gender", "os", "browser", "state", "state_group", "duration", "event"]
    feature_cols = [c for c in processed.columns if c not in ignore_cols]
    
    X_num = processed[feature_cols].copy()
    # Impute any missing/infinite with median
    for c in X_num.columns:
        X_num[c] = X_num[c].replace([np.inf, -np.inf], np.nan)
        if X_num[c].isnull().sum() > 0:
            X_num[c] = X_num[c].fillna(X_num[c].median())
            
    X_all = pd.concat([X_num, dummies], axis=1)
    
    # Check multicollinearity via correlation matrix
    corr_matrix = X_all.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    dropped_cols = []
    for col in upper.columns:
        if any(upper[col] > collinearity_threshold):
            dropped_cols.append(col)
            
    X_selected = X_all.drop(columns=dropped_cols)
    
    # Final dataframe with targets
    final_df = pd.concat([
        processed[["userId", "duration", "event"]],
        X_selected
    ], axis=1)
    
    return final_df, corr_matrix, dropped_cols
