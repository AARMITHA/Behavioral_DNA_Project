import yfinance as yf
import pandas as pd


def load_data(ticker: str, period="5y", interval="1d") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval)

    # 🔥 Fix MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.dropna(inplace=True)
    return df