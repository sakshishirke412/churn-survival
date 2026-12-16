"""Unit tests for synthetic game simulator and coefficient recovery."""

from src.simulate import simulate_game_churn_data, verify_coefficient_recovery


def test_simulate_game_churn_data_properties():
    """Verify shape, censoring rates, and values of simulated game data."""
    df, true_betas = simulate_game_churn_data(n_players=500, seed=123)
    
    assert len(df) == 500
    assert "duration" in df.columns
    assert "event" in df.columns
    assert (df["duration"] > 0).all()
    # Churn rate should be reasonable (between 20% and 80%)
    churn_rate = df["event"].mean()
    assert 0.20 <= churn_rate <= 0.80
    assert len(true_betas) == 3


def test_cox_recovers_planted_coefficients():
    """Verify that Cox PH successfully recovers planted ground-truth hazard effects."""
    # Simulate a cohort of 1500 players for statistical precision
    df, true_betas = simulate_game_churn_data(n_players=1500, seed=42)
    recovery_df, _cph = verify_coefficient_recovery(df, true_betas)
    
    # Assert every single planted coefficient lies within its estimated 95% confidence interval
    for _, row in recovery_df.iterrows():
        assert row["within_95_ci"], (
            f"Feature {row['feature']} failed recovery! "
            f"Planted: {row['planted_beta']}, Est: {row['estimated_beta']}, "
            f"CI: [{row['ci_lower_95']:.3f}, {row['ci_upper_95']:.3f}]"
        )
        assert row["abs_error"] < 0.15, (
            f"Absolute estimation error for {row['feature']} is too large ({row['abs_error']:.3f})"
        )
