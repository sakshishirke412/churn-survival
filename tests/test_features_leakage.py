"""Unit tests proving zero data leakage in feature extraction."""

import pandas as pd
import pytest

from src.features import (
    extract_leakage_safe_features,
    postprocess_features,
)


@pytest.fixture
def sample_user_log():
    """Create a user with events inside and far beyond the 7-day window."""
    base_ts = pd.Timestamp("2018-10-01 00:00:00")
    
    events = [
        # Inside 7-day window: Days 0, 1, 2, 5
        {
            "userId": "user_A",
            "ts": base_ts + pd.Timedelta(hours=2),
            "sessionId": 1,
            "page": "NextSong",
            "length": 200.0,
            "artist": "Radiohead",
            "level": "free",
            "gender": "M",
            "userAgent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/70.0",
            "location": "Miami, FL"
        },
        {
            "userId": "user_A",
            "ts": base_ts + pd.Timedelta(days=1),
            "sessionId": 1,
            "page": "Thumbs Up",
            "length": None,
            "artist": None,
            "level": "free",
            "gender": "M",
            "userAgent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/70.0",
            "location": "Miami, FL"
        },
        {
            "userId": "user_A",
            "ts": base_ts + pd.Timedelta(days=5),
            "sessionId": 2,
            "page": "Roll Advert",
            "length": None,
            "artist": None,
            "level": "free",
            "gender": "M",
            "userAgent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/70.0",
            "location": "Miami, FL"
        },
        # Outside 7-day window: Day 15, Day 25, Day 40
        {
            "userId": "user_A",
            "ts": base_ts + pd.Timedelta(days=15),
            "sessionId": 5,
            "page": "NextSong",
            "length": 300.0,
            "artist": "Coldplay",
            "level": "paid",
            "gender": "M",
            "userAgent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/70.0",
            "location": "Miami, FL"
        },
        {
            "userId": "user_A",
            "ts": base_ts + pd.Timedelta(days=25),
            "sessionId": 6,
            "page": "Thumbs Down",
            "length": None,
            "artist": None,
            "level": "paid",
            "gender": "M",
            "userAgent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/70.0",
            "location": "Miami, FL"
        }
    ]
    return pd.DataFrame(events)


@pytest.fixture
def sample_targets():
    """Targets table matching user_A."""
    base_ts = pd.Timestamp("2018-10-01 00:00:00")
    return pd.DataFrame([{
        "userId": "user_A",
        "start_time": base_ts,
        "churn_time": pd.NaT,
        "last_event": base_ts + pd.Timedelta(days=40),
        "observation_end": base_ts + pd.Timedelta(days=40),
        "duration": 40.0,
        "event": 0,
        "is_early_churn": False
    }])


def test_no_leakage_after_cutoff(sample_user_log, sample_targets):
    """Prove that adding or modifying events strictly after Day 7 has 0 effect on features."""
    # 1. Base feature extraction
    feat_original = extract_leakage_safe_features(sample_user_log, sample_targets, window_days=7.0)
    
    # 2. Corrupt/inflate post-cutoff events dramatically: add 10,000 extra songs and errors on Day 20
    mutated_log = sample_user_log.copy()
    future_events = []
    base_ts = pd.Timestamp("2018-10-01 00:00:00")
    for i in range(100):
        future_events.append({
            "userId": "user_A",
            "ts": base_ts + pd.Timedelta(days=20, hours=i % 24),
            "sessionId": 999,
            "page": "Thumbs Down" if i % 2 == 0 else "Error",
            "length": 500.0,
            "artist": f"FutureArtist_{i}",
            "level": "paid",
            "gender": "M",
            "userAgent": "Mozilla/5.0 (iPhone; CPU iPhone OS 14_0 like Mac OS X) AppleWebKit/605.1.15",
            "location": "Los Angeles, CA"
        })
    mutated_log = pd.concat([mutated_log, pd.DataFrame(future_events)], ignore_index=True)
    
    feat_after_future_mutation = extract_leakage_safe_features(mutated_log, sample_targets, window_days=7.0)
    
    # 3. Assert exact equality across all numeric features
    numeric_cols = [
        "sessions_per_day", "songs_per_session", "daily_listening_hours",
        "active_days", "activity_trend", "thumbs_up_per_day",
        "thumbs_down_per_day", "roll_advert_per_day", "error_per_day"
    ]
    for col in numeric_cols:
        val1 = feat_original[col].iloc[0]
        val2 = feat_after_future_mutation[col].iloc[0]
        assert pytest.approx(val1, abs=1e-6) == val2, f"Leakage detected in column {col}!"
        
    # Check that tier remains 'free' from window, NOT contaminated by 'paid' on day 15/20
    assert feat_original["level"].iloc[0] == "free"
    assert feat_after_future_mutation["level"].iloc[0] == "free"
    
    # Check that OS remains 'Windows', NOT contaminated by iPhone on day 20
    assert feat_original["os"].iloc[0] == "Windows"
    assert feat_after_future_mutation["os"].iloc[0] == "Windows"


def test_postprocess_multicollinearity():
    """Test multicollinearity detection and categorical dummy creation."""
    df = pd.DataFrame({
        "userId": ["1", "2", "3", "4", "5"],
        "duration": [10.0, 20.0, 30.0, 40.0, 50.0],
        "event": [1, 0, 1, 0, 1],
        "feature_a": [1.0, 2.0, 3.0, 4.0, 5.0],
        "feature_a_copy": [1.0001, 2.0001, 3.0001, 4.0001, 5.0001], # collinear r ~ 1.0
        "feature_b": [1.0, 5.0, 5.0, 1.0, 3.0],
        "level": ["free", "paid", "free", "paid", "free"],
        "gender": ["M", "M", "F", "F", "M"],
        "os": ["Windows", "Mac", "Linux", "Windows", "Mac"],
        "browser": ["Chrome", "Firefox", "Chrome", "Safari", "Chrome"],
        "state": ["CA", "NY", "TX", "CA", "FL"]
    })
    final_df, _corr_mat, dropped_cols = postprocess_features(df, collinearity_threshold=0.85)
    
    assert "feature_a_copy" in dropped_cols
    assert "feature_a_copy" not in final_df.columns
    assert "is_paid" in final_df.columns
    assert "is_male" in final_df.columns
