from src.data_loader import load_data
from src.feature_engineering import add_features
from src.risk_index import compute_risk_index
from src.anomaly_model import train_isolation_forest, predict_anomalies
from src.evaluation import evaluate_model


def main():

    ticker = "ADANIENT.NS"

    df = load_data(ticker)
    df = add_features(df)

    feature_cols = [
        "rolling_vol",
        "elasticity_roll",
        "acf1",
        "liq_ratio_roll"
    ]

    split = int(len(df) * 0.7)

    train = df.iloc[:split].copy()
    test = df.iloc[split:].copy()

    model, scaler = train_isolation_forest(train, feature_cols)
    test = predict_anomalies(model, scaler, test, feature_cols)

    results, crash_stats = evaluate_model(test)

    print("\nEvaluation Results:")
    print(results)
    print(crash_stats)

    print("\nRisk Distribution:")
    print(test["Risk_Level"].value_counts(normalize=True))


if __name__ == "__main__":
    main()