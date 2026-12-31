"""量化策略集合：基于 pandas 的信号生成器

每个策略实现 generate_signals(df) -> DataFrame，新增 'signal' 列：
    +1 买入, -1 卖出, 0 无信号
"""
import numpy as np
import pandas as pd
import ta


class BaseStrategy:
    name: str = "base"
    description: str = ""
    default_params: dict = {}

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def latest_signal(self, df: pd.DataFrame) -> int:
        sdf = self.generate_signals(df)
        if "signal" not in sdf.columns or sdf.empty:
            return 0
        last = int(sdf["signal"].iloc[-1])
        return last if last in (-1, 0, 1) else 0


class MaCrossStrategy(BaseStrategy):
    name = "均线交叉"
    description = "5日均线上穿20日均线买入，下穿卖出"
    default_params = {"fast_period": 5, "slow_period": 20}

    def __init__(self, fast_period: int = 5, slow_period: int = 20):
        self.fast_period = fast_period
        self.slow_period = slow_period

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["ma_fast"] = df["close"].rolling(self.fast_period).mean()
        df["ma_slow"] = df["close"].rolling(self.slow_period).mean()
        diff = df["ma_fast"] - df["ma_slow"]
        cross = np.sign(diff).diff()
        df["signal"] = 0
        df.loc[cross > 0, "signal"] = 1
        df.loc[cross < 0, "signal"] = -1
        return df


class MacdStrategy(BaseStrategy):
    name = "MACD"
    description = "MACD 金叉买入，死叉卖出"
    default_params = {"fast": 12, "slow": 26, "signal": 9}

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.fast = fast
        self.slow = slow
        self.signal = signal

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        macd = ta.trend.MACD(
            df["close"],
            window_fast=self.fast,
            window_slow=self.slow,
            window_sign=self.signal,
        )
        df["macd"] = macd.macd()
        df["macd_signal"] = macd.macd_signal()
        cross = np.sign(df["macd"] - df["macd_signal"]).diff()
        df["signal"] = 0
        df.loc[cross > 0, "signal"] = 1
        df.loc[cross < 0, "signal"] = -1
        return df


class RsiStrategy(BaseStrategy):
    name = "RSI 超买超卖"
    description = "RSI<30 超卖买入，>70 超买卖出"
    default_params = {"window": 14, "oversold": 30, "overbought": 70}

    def __init__(self, window: int = 14, oversold: int = 30, overbought: int = 70):
        self.window = window
        self.oversold = oversold
        self.overbought = overbought

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["rsi"] = ta.momentum.rsi(df["close"], window=self.window)
        df["signal"] = 0
        buy = (df["rsi"].shift(1) < self.oversold) & (df["rsi"] >= self.oversold)
        sell = (df["rsi"].shift(1) > self.overbought) & (df["rsi"] <= self.overbought)
        df.loc[buy, "signal"] = 1
        df.loc[sell, "signal"] = -1
        return df


class BollingerBreakStrategy(BaseStrategy):
    name = "布林带突破"
    description = "收盘突破上轨买入，跌破下轨卖出"
    default_params = {"window": 20, "n_std": 2}

    def __init__(self, window: int = 20, n_std: float = 2):
        self.window = window
        self.n_std = n_std

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        boll = ta.volatility.BollingerBands(
            df["close"], window=self.window, window_dev=self.n_std
        )
        df["boll_mid"] = boll.bollinger_mavg()
        df["boll_upper"] = boll.bollinger_hband()
        df["boll_lower"] = boll.bollinger_lband()
        df["signal"] = 0
        df.loc[df["close"] > df["boll_upper"], "signal"] = 1
        df.loc[df["close"] < df["boll_lower"], "signal"] = -1
        return df


class DualMaFilterStrategy(BaseStrategy):
    name = "双均线+量能过滤"
    description = "5/20 均线交叉且量能放大时买入"
    default_params = {"fast": 5, "slow": 20, "vol_mult": 1.5}

    def __init__(self, fast: int = 5, slow: int = 20, vol_mult: float = 1.5):
        self.fast = fast
        self.slow = slow
        self.vol_mult = vol_mult

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["ma_fast"] = df["close"].rolling(self.fast).mean()
        df["ma_slow"] = df["close"].rolling(self.slow).mean()
        df["vol_ma"] = df["volume"].rolling(self.fast).mean()
        cross = np.sign(df["ma_fast"] - df["ma_slow"]).diff()
        df["signal"] = 0
        buy = (cross > 0) & (df["volume"] > df["vol_ma"] * self.vol_mult)
        df.loc[buy, "signal"] = 1
        df.loc[cross < 0, "signal"] = -1
        return df


class VolatilityStopStrategy(BaseStrategy):
    """波动率阈值止损（同花顺）

    买入: 最大回撤率 < buy_drawdown(默认3%) 且 bias 下移
    卖出: 最大回撤率 > sell_drawdown(默认8%) 且 bias 上移

    最大回撤率 = (rolling_peak - close) / rolling_peak * 100
        0 表示在滚动最高点（低风险），数值越大表示离高点越远（高风险）
    bias = (close - MA) / MA * 100
        bias 下移 = bias 比昨日下降（价格回踩 MA 下方）
        bias 上移 = bias 比昨日上升（价格反弹离开 MA）
    """
    name = "波动率阈值止损"
    description = "最大回撤率<3%且bias下移买入；>8%且bias上移卖出"
    default_params = {"drawdown_window": 20, "bias_window": 20,
                      "buy_drawdown": 3.0, "sell_drawdown": 8.0}

    def __init__(self, drawdown_window: int = 20, bias_window: int = 20,
                 buy_drawdown: float = 3.0, sell_drawdown: float = 8.0):
        self.drawdown_window = drawdown_window
        self.bias_window = bias_window
        self.buy_drawdown = buy_drawdown
        self.sell_drawdown = sell_drawdown

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # 最大回撤率（百分比，0 = 在滚动最高点）
        rolling_peak = df["close"].rolling(self.drawdown_window).max()
        df["drawdown_pct"] = (rolling_peak - df["close"]) / rolling_peak * 100

        # BIAS = (close - MA) / MA * 100
        ma = df["close"].rolling(self.bias_window).mean()
        df["bias"] = (df["close"] - ma) / ma * 100
        df["bias_diff"] = df["bias"].diff()

        df["signal"] = 0
        # 买入：低回撤 + bias 下移（趋势中回踩买点）
        buy = (df["drawdown_pct"] < self.buy_drawdown) & (df["bias_diff"] < 0)
        df.loc[buy, "signal"] = 1
        # 卖出：高回撤 + bias 上移（下跌中反弹卖点）
        sell = (df["drawdown_pct"] > self.sell_drawdown) & (df["bias_diff"] > 0)
        df.loc[sell, "signal"] = -1
        return df


class LimitUpPullbackStrategy(BaseStrategy):
    """涨停回踩加仓（用户 idea）

    1. 涨停日 T，T+1~T+N 调整期所有 low 不破 T 日 low → T+N 日收盘买入
    2. 收盘价跌破 MA5 → 卖出

    limit_pct: 涨停阈值（主板 9.5% 捕捉 10%；创业/科创 19.5%；北交所 29.5%）
    pullback_days: 调整天数（用户 idea = 2 天）
    ma_window: 卖出参考的均线周期（用户 idea = 5 日线）
    """
    name = "涨停回踩加仓"
    description = "涨停后2日不破涨停日低点买入；跌破5日均线卖出"
    default_params = {"limit_pct": 9.5, "pullback_days": 2, "ma_window": 5}

    def __init__(self, limit_pct: float = 9.5, pullback_days: int = 2,
                 ma_window: int = 5):
        self.limit_pct = limit_pct
        self.pullback_days = max(1, int(pullback_days))
        self.ma_window = ma_window

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # 涨停识别
        df["prev_close"] = df["close"].shift(1)
        df["pct_change"] = (df["close"] - df["prev_close"]) / df["prev_close"] * 100
        df["is_limit_up"] = df["pct_change"] >= self.limit_pct

        # 卖出参考均线
        df[f"ma{self.ma_window}"] = df["close"].rolling(self.ma_window).mean()

        # 涨停日 T 的最低价（非涨停日为 NaN）
        df["limit_low"] = df["low"].where(df["is_limit_up"])
        # 在 T+N 日判断时，需要 T 日的 limit_low → 把 limit_low 前移 N 位
        # 这样在 T+N 行，limit_low_shifted 就是 T 日的涨停低点
        df["limit_low_shifted"] = df["limit_low"].shift(self.pullback_days)
        # rolling(N).min() 在 T+N 行覆盖 T+1..T+N 的 low
        df["min_low_pullback"] = df["low"].rolling(self.pullback_days).min()

        df["signal"] = 0
        # 买入：T 日涨停 + T+1..T+N 最低点 >= T 日 low（所有调整日都不破涨停低点）
        buy = (df["limit_low_shifted"].notna() &
               (df["min_low_pullback"] >= df["limit_low_shifted"]))
        # 卖出：收盘价跌破 N 日均线
        sell = df["close"] < df[f"ma{self.ma_window}"]

        df.loc[buy, "signal"] = 1
        # 卖出优先（风险管理 > 进场；如果同日涨停回踩+跌破均线，说明回踩破位，不买）
        df.loc[sell, "signal"] = -1
        return df


STRATEGY_REGISTRY = {
    "ma_cross": MaCrossStrategy,
    "macd": MacdStrategy,
    "rsi": RsiStrategy,
    "bollinger": BollingerBreakStrategy,
    "dual_ma_filter": DualMaFilterStrategy,
    "volatility_stop": VolatilityStopStrategy,
    "limit_up_pullback": LimitUpPullbackStrategy,
}
