"""多策略综合趋势评分"""
import numpy as np
import pandas as pd

from .strategies import (
    MaCrossStrategy, MacdStrategy, RsiStrategy,
    BollingerBreakStrategy, DualMaFilterStrategy,
)

STRATEGY_WEIGHTS = {
    "ma_cross": 1.0,
    "macd": 1.0,
    "rsi": 0.8,
    "bollinger": 0.7,
    "dual_ma_filter": 1.2,
}
MIN_BARS = 60

_BULL_REASONS = {
    "ma_cross": "均线金叉",
    "macd": "MACD 金叉",
    "rsi": "RSI 超卖反弹",
    "bollinger": "突破布林上轨",
    "dual_ma_filter": "均线多头 + 量能放大",
}
_BEAR_REASONS = {
    "ma_cross": "均线死叉",
    "macd": "MACD 死叉",
    "rsi": "RSI 超买回调",
    "bollinger": "跌破布林下轨",
    "dual_ma_filter": "均线空头",
}


def _price_history(df):
    columns = ["date", "open", "high", "low", "close", "volume"]
    if df is None or df.empty:
        frame = pd.DataFrame(columns=columns)
    else:
        frame = df[columns].copy()
        dates = pd.to_datetime(frame.date, errors="raise")
        if dates.isna().any() or dates.duplicated().any():
            raise ValueError("行情日期缺失或重复")
        frame["date"] = dates.dt.strftime("%Y-%m-%d")
        frame = frame.sort_values("date").reset_index(drop=True)
        for column in columns[1:]:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        if not np.isfinite(frame[columns[1:]]).all().all():
            raise ValueError("行情包含缺失或非有限数值")
        if (frame[["open", "high", "low", "close"]] <= 0).any().any() or (frame.volume < 0).any():
            raise ValueError("行情价格或成交量无效")
    for window in (5, 20, 60):
        frame[f"ma{window}"] = frame.close.rolling(window).mean()
    frame["score"] = np.nan
    return frame


def _ma_structure(history):
    if len(history) < MIN_BARS:
        return "数据不足"
    last = history.iloc[-1]
    if last.ma5 > last.ma20 > last.ma60:
        return "多头排列"
    if last.ma5 < last.ma20 < last.ma60:
        return "空头排列"
    return "均线交织"


def score_trend(df: pd.DataFrame) -> dict:
    """逐日统计原策略触发事件，均线结构独立展示，不把零信号视为横盘。"""
    history = _price_history(df)
    base = {
        "max_score": round(sum(STRATEGY_WEIGHTS.values()), 2),
        "min_bars": MIN_BARS, "history": history, "warnings": [],
        "ma_structure": _ma_structure(history), "valid_strategies": 0,
        "strategy_count": len(STRATEGY_WEIGHTS),
    }
    if len(history) < MIN_BARS:
        return {
            **base, "score": None, "verdict": "数据不足",
            "status": "insufficient", "breakdown": [],
        }

    strategies = {
        "ma_cross": MaCrossStrategy(),
        "macd": MacdStrategy(),
        "rsi": RsiStrategy(),
        "bollinger": BollingerBreakStrategy(),
        "dual_ma_filter": DualMaFilterStrategy(),
    }

    breakdown = []
    daily_score = pd.Series(0.0, index=history.index)
    warnings = []
    for key, strat in strategies.items():
        weight = STRATEGY_WEIGHTS.get(key, 1.0)
        try:
            signals = strat.generate_signals(history.drop(columns="score"))["signal"]
            if not signals.index.equals(history.index) or not signals.isin([-1, 0, 1]).all():
                raise ValueError("策略信号缺失、错位或不在 -1/0/1 范围")
            vote = int(signals.iloc[-1])
        except Exception as e:
            warnings.append(f"{strat.name}计算失败: {e}")
            breakdown.append({
                "strategy": strat.name, "vote": None, "weight": weight,
                "contribution": None, "reason": f"计算失败: {e}",
                "last_signal_date": None, "last_signal": None, "status": "error",
            })
            continue
        daily_score += signals * weight
        usable = signals.iloc[MIN_BARS - 1:]
        triggered = usable[usable.ne(0)]
        last_index = triggered.index[-1] if not triggered.empty else None
        contribution = vote * weight
        if vote > 0:
            reason = _BULL_REASONS.get(key, "看涨信号")
        elif vote < 0:
            reason = _BEAR_REASONS.get(key, "看跌信号")
        else:
            reason = "当日未触发"
        breakdown.append({
            "strategy": strat.name, "vote": vote, "weight": weight,
            "contribution": round(contribution, 2), "reason": reason,
            "last_signal_date": history.at[last_index, "date"] if last_index is not None else None,
            "last_signal": int(signals.at[last_index]) if last_index is not None else None,
            "status": "ok",
        })

    if warnings:
        return {
            **base, "score": None, "verdict": "计算不完整", "status": "partial",
            "breakdown": breakdown, "warnings": warnings,
            "valid_strategies": len(strategies) - len(warnings),
        }

    # Preserve the original 60-bar minimum; warm-up days are unavailable, not zero.
    history.loc[MIN_BARS - 1:, "score"] = daily_score.iloc[MIN_BARS - 1:].round(2)
    total = float(history.score.iloc[-1])
    if total >= 2:
        verdict = "偏多触发"
    elif total <= -2:
        verdict = "偏空触发"
    elif not any(row["vote"] for row in breakdown):
        verdict = "无新触发"
    else:
        verdict = "少量或分歧触发"

    return {
        **base, "score": total, "verdict": verdict, "status": "ok",
        "breakdown": breakdown, "valid_strategies": len(strategies),
    }
