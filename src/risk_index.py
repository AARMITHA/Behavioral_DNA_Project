import numpy as np


def compute_risk_index(df, feature_cols):
    """
    Z-score based deviation index (Behavioral DNA distance)
    """

    baseline_mean = df[feature_cols].mean()
    baseline_std = df[feature_cols].std()

    z_scores = (df[feature_cols] - baseline_mean) / baseline_std
    df["risk_index"] = np.sqrt((z_scores ** 2).sum(axis=1))

    return df