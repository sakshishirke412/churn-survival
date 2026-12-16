"""Unit tests for survival target creation and data cleaning."""

import pandas as pd
import pytest

from src.survival_targets import (
    clean_sparkify_data,
    compute_survival_targets,
    get_survival_summary_stats,
)


@pytest.fixture
def sample_events():
    """Create sample event dataframe simulating raw Sparkify logs."""
    data = [
        # User 1: churns at day 10
        {"userId": "1", "ts": 1538352000000, "registration": 1538352000000, "page": "NextSong"}, # day 0
        {"userId": "1", "ts": 1539216000000, "registration": 1538352000000, "page": "Cancellation Confirmation"}, # day 10
        
        # User 2: early churn at day 3 (< 7 days)
        {"userId": "2", "ts": 1538352000000, "registration": 1538352000000, "page": "NextSong"}, # day 0
        {"userId": "2", "ts": 1538611200000, "registration": 1538352000000, "page": "Cancellation Confirmation"}, # day 3
        
        # User 3: censored at day 30 (no churn)
        {"userId": "3", "ts": 1538352000000, "registration": 1538352000000, "page": "NextSong"}, # day 0
        {"userId": "3", "ts": 1540944000000, "registration": 1538352000000, "page": "Thumbs Up"}, # day 30
        
        # Logged-out / empty userId rows
        {"userId": "", "ts": 1538352000000, "registration": 1538352000000, "page": "Home"},
        {"userId": None, "ts": 1538352000000, "registration": 1538352000000, "page": "Login"},
    ]
    return pd.DataFrame(data)


def test_clean_sparkify_data(sample_events):
    cleaned = clean_sparkify_data(sample_events)
    # Check that empty and None userIds are dropped
    assert "" not in cleaned["userId"].values
    assert cleaned["userId"].isnull().sum() == 0
    assert len(cleaned) == 6
    assert pd.api.types.is_datetime64_any_dtype(cleaned["ts"])
    assert pd.api.types.is_datetime64_any_dtype(cleaned["registration"])


def test_compute_survival_targets_include_strategy(sample_events):
    cleaned = clean_sparkify_data(sample_events)
    targets = compute_survival_targets(cleaned, early_churn_strategy="include", feature_window_days=7.0)
    
    assert len(targets) == 3
    # Check user 1 (churned at day 10)
    u1 = targets[targets["userId"] == "1"].iloc[0]
    assert u1["event"] == 1
    assert pytest.approx(u1["duration"], rel=1e-2) == 10.0
    assert not u1["is_early_churn"]
    
    # Check user 2 (early churn at day 3)
    u2 = targets[targets["userId"] == "2"].iloc[0]
    assert u2["event"] == 1
    assert pytest.approx(u2["duration"], rel=1e-2) == 3.0
    assert u2["is_early_churn"]
    
    # Check user 3 (censored at day 30)
    u3 = targets[targets["userId"] == "3"].iloc[0]
    assert u3["event"] == 0
    assert pytest.approx(u3["duration"], rel=1e-2) == 30.0
    assert not u3["is_early_churn"]


def test_compute_survival_targets_exclude_strategy(sample_events):
    cleaned = clean_sparkify_data(sample_events)
    targets = compute_survival_targets(cleaned, early_churn_strategy="exclude", feature_window_days=7.0)
    
    # User 2 should be excluded
    assert len(targets) == 2
    assert "2" not in targets["userId"].values


def test_survival_summary_stats(sample_events):
    cleaned = clean_sparkify_data(sample_events)
    targets = compute_survival_targets(cleaned, early_churn_strategy="include", feature_window_days=7.0)
    stats = get_survival_summary_stats(targets)
    
    assert stats["total_users"] == 3
    assert stats["churn_count"] == 2
    assert stats["censored_count"] == 1
    assert pytest.approx(stats["churn_rate"], rel=1e-2) == 2 / 3
    assert pytest.approx(stats["censoring_rate"], rel=1e-2) == 1 / 3
