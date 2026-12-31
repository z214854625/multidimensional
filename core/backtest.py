"""基于 pandas 的轻量回测引擎"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict
    signals: pd.DataFrame


def run_backtest(df: pd.DataFrame, strategy, cash: float = 1_000_000,
                 commission: float = 0.00025) -> BacktestResult:
    """跑回测。df 需含 date/open/high/low/close/volume 列"""
    if df is None or df.empty:
        raise ValueError("K线数据为空")

    sdf = strategy.generate_signals(df)
    sdf = sdf.dropna(subset=["close"]).reset_index(drop=True)
    if "signal" not in sdf.columns:
        raise ValueError("策略未生成 signal 列")

    position = 0
    cash_left = float(cash)
    last_buy_price = 0.0
    trades = []
    equity_curve = []

    for _, row in sdf.iterrows():
        sig = int(row["signal"]) if pd.notna(row["signal"]) else 0
        price = float(row["close"])
        date = row["date"]

        if sig == 1 and position == 0:
            # A 股 1 手 = 100 股，但高价股（如后复权茅台）1M 本钱不够 1 手时
            # 按 1 股兜底，避免完全无法交易
            max_affordable = int(cash_left * 0.95 / price)
            shares = (max_affordable // 100) * 100 if max_affordable >= 100 else max_affordable
            if shares > 0:
                cost = shares * price * (1 + commission)
                cash_left -= cost
                position = shares
                last_buy_price = price
                trades.append({
                    "date": date, "side": "buy", "price": price,
                    "shares": shares, "pnl": 0.0,
                })
        elif sig == -1 and position > 0:
            proceeds = position * price * (1 - commission)
            pnl = position * (price - last_buy_price) - position * price * commission * 2
            cash_left += proceeds
            trades.append({
                "date": date, "side": "sell", "price": price,
                "shares": position, "pnl": round(pnl, 2),
            })
            position = 0
            last_buy_price = 0.0

        equity_curve.append({"date": date, "equity": cash_left + position * price})

    eq_df = pd.DataFrame(equity_curve)
    tr_df = pd.DataFrame(trades)
    metrics = _compute_metrics(eq_df, tr_df, cash)
    return BacktestResult(equity_curve=eq_df, trades=tr_df,
                          metrics=metrics, signals=sdf)


def _compute_metrics(eq_df: pd.DataFrame, tr_df: pd.DataFrame,
                     initial_cash: float) -> dict:
    if len(eq_df) < 2:
        return {"initial_cash": initial_cash, "final_equity": initial_cash,
                "total_return_pct": 0, "annual_return_pct": 0,
                "max_drawdown_pct": 0, "sharpe": 0,
                "num_trades": 0, "win_rate_pct": 0, "profit_factor": 0}

    eq_df = eq_df.copy()
    eq_df["ret"] = eq_df["equity"].pct_change()

    final = float(eq_df["equity"].iloc[-1])
    total_return = (final / initial_cash - 1) * 100

    dates = pd.to_datetime(eq_df["date"])
    days = (dates.iloc[-1] - dates.iloc[0]).days
    annual_return = ((final / initial_cash) ** (365 / max(days, 1)) - 1) * 100 if days > 0 else 0

    eq_df["peak"] = eq_df["equity"].cummax()
    eq_df["dd"] = (eq_df["peak"] - eq_df["equity"]) / eq_df["peak"]
    max_dd = float(eq_df["dd"].max() * 100)

    daily_ret = eq_df["ret"].dropna()
    sharpe = (float(daily_ret.mean()) / float(daily_ret.std()) * (252 ** 0.5)
              if daily_ret.std() > 0 else 0)

    if not tr_df.empty and "pnl" in tr_df.columns:
        sells = tr_df[tr_df["side"] == "sell"]
        wins = sells[sells["pnl"] > 0]
        losses = sells[sells["pnl"] < 0]
        win_rate = (len(wins) / len(sells) * 100) if len(sells) > 0 else 0
        gross_profit = float(wins["pnl"].sum()) if len(wins) > 0 else 0
        gross_loss = abs(float(losses["pnl"].sum())) if len(losses) > 0 else 0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")
    else:
        win_rate = 0
        profit_factor = 0

    return {
        "initial_cash": initial_cash,
        "final_equity": round(final, 2),
        "total_return_pct": round(total_return, 2),
        "annual_return_pct": round(annual_return, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "num_trades": len(tr_df) // 2,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2) if profit_factor != float("inf") else float("inf"),
    }


def compute_benchmark_metrics(index_df: pd.DataFrame,
                               initial_cash: float = 1_000_000) -> dict:
    """计算指数 buy-and-hold 基准指标（对比策略用）

    index_df 需含 date/close 列。模拟"首日全仓买入、持有到期"的收益。
    """
    if index_df is None or index_df.empty or "close" not in index_df.columns:
        return {"initial_cash": initial_cash, "final_equity": initial_cash,
                "total_return_pct": 0, "annual_return_pct": 0,
                "max_drawdown_pct": 0, "sharpe": 0}

    df = index_df.copy().dropna(subset=["close"]).reset_index(drop=True)
    if len(df) < 2:
        return {"initial_cash": initial_cash, "final_equity": initial_cash,
                "total_return_pct": 0, "annual_return_pct": 0,
                "max_drawdown_pct": 0, "sharpe": 0}

    first_close = float(df["close"].iloc[0])
    last_close = float(df["close"].iloc[-1])
    shares = initial_cash / first_close
    final = shares * last_close

    total_return = (final / initial_cash - 1) * 100

    dates = pd.to_datetime(df["date"])
    days = (dates.iloc[-1] - dates.iloc[0]).days
    annual_return = ((final / initial_cash) ** (365 / max(days, 1)) - 1) * 100 if days > 0 else 0

    cum_equity = shares * df["close"]
    peak = cum_equity.cummax()
    dd = (peak - cum_equity) / peak
    max_dd = float(dd.max() * 100)

    daily_ret = cum_equity.pct_change().dropna()
    sharpe = (float(daily_ret.mean()) / float(daily_ret.std()) * (252 ** 0.5)
              if daily_ret.std() > 0 else 0)

    return {
        "initial_cash": initial_cash,
        "final_equity": round(final, 2),
        "total_return_pct": round(total_return, 2),
        "annual_return_pct": round(annual_return, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
    }


def compute_benchmark_equity_curve(index_df: pd.DataFrame,
                                    initial_cash: float = 1_000_000) -> pd.DataFrame:
    """计算基准 buy-and-hold 资金曲线（用于和策略资金曲线叠加画图）"""
    if index_df is None or index_df.empty or "close" not in index_df.columns:
        return pd.DataFrame()

    df = index_df.copy().dropna(subset=["close"]).reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()

    first_close = float(df["close"].iloc[0])
    shares = initial_cash / first_close

    return pd.DataFrame({
        "date": df["date"].astype(str),
        "equity": (shares * df["close"].astype(float)).values,
    })
