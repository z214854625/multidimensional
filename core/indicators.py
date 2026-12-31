"""技术指标计算：封装 ta 库，统一列名"""
import pandas as pd
import ta


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """给 K 线 DataFrame 加常用指标列"""
    if df is None or df.empty or "close" not in df.columns:
        return df if df is not None else pd.DataFrame()
    df = df.copy()
    df = df.dropna(subset=["close"]).reset_index(drop=True)

    df["ma5"] = ta.trend.sma_indicator(df["close"], window=5)
    df["ma10"] = ta.trend.sma_indicator(df["close"], window=10)
    df["ma20"] = ta.trend.sma_indicator(df["close"], window=20)
    df["ma60"] = ta.trend.sma_indicator(df["close"], window=60)

    macd = ta.trend.MACD(df["close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()

    df["rsi_14"] = ta.momentum.rsi(df["close"], window=14)

    boll = ta.volatility.BollingerBands(df["close"])
    df["boll_mid"] = boll.bollinger_mavg()
    df["boll_upper"] = boll.bollinger_hband()
    df["boll_lower"] = boll.bollinger_lband()

    if {"high", "low"}.issubset(df.columns):
        stoch = ta.momentum.StochasticOscillator(df["high"], df["low"], df["close"])
        df["k"] = stoch.stoch()
        df["d"] = stoch.stoch_signal()
        df["j"] = 3 * df["k"] - 2 * df["d"]

    return df
