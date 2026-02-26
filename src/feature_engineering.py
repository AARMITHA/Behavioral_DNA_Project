import pandas as pd
import numpy as np


def add_features(df: pd.DataFrame) -> pd.DataFrame:

    # Returns
    df["returns"] = df["Close"].pct_change()

    # Gene 1: Volatility
    df["rolling_vol"] = df["returns"].rolling(20).std()

    # Gene 2: Volume Elasticity
    df["vol_change"] = df["Volume"].pct_change()
    df["elasticity"] = df["vol_change"] / df["returns"]
    df["elasticity_roll"] = df["elasticity"].rolling(20).mean()

    # Gene 3: Autocorrelation
    df["acf1"] = df["returns"].rolling(20).apply(
        lambda x: pd.Series(x).autocorr(lag=1)
    )

    # Gene 4: Liquidity Proxy
    df["range"] = (df["High"] - df["Low"]) / df["Close"]
    df["liq_ratio"] = df["Volume"] / df["range"]
    df["liq_ratio_roll"] = df["liq_ratio"].rolling(20).mean()

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    return df