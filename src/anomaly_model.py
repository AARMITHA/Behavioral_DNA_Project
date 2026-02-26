from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def train_isolation_forest(train_df, feature_cols, contamination=0.05):

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols])

    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    model.fit(X_train)

    return model, scaler


def predict_anomalies(model, scaler, test_df, feature_cols):

    X_test = scaler.transform(test_df[feature_cols])

    test_df["anomaly_flag"] = model.predict(X_test)
    test_df["anomaly_score"] = model.decision_function(X_test)

    test_df["Risk_Level"] = test_df["anomaly_flag"].apply(
        lambda x: "High" if x == -1 else "Low"
    )

    return test_df