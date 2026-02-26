def evaluate_model(test_df, horizon=5, crash_threshold=-0.05):

    test_df["future_return"] = (
        test_df["Close"].pct_change(horizon).shift(-horizon)
    )

    high_risk = test_df[test_df["Risk_Level"] == "High"]
    low_risk = test_df[test_df["Risk_Level"] == "Low"]

    results = {
        "high_risk_avg_future_return": high_risk["future_return"].mean(),
        "low_risk_avg_future_return": low_risk["future_return"].mean(),
    }

    # Crash definition
    test_df["crash"] = test_df["future_return"] < crash_threshold

    crash_given_high = (
        high_risk["future_return"].lt(crash_threshold).mean()
    )

    baseline_crash = test_df["crash"].mean()

    crash_stats = {
        "crash_probability_given_high_risk": crash_given_high,
        "baseline_crash_probability": baseline_crash,
    }

    return results, crash_stats