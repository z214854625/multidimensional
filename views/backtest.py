"""策略回测页"""
import os
import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import backtest, data_loader, strategies

st.title("⚙️ 策略回测")

c1, c2, c3 = st.columns(3)
with c1:
    market = st.selectbox("市场", ["A", "HK", "US"], key="bt_market")
with c2:
    code = st.text_input("股票代码", value="600519", key="bt_code")
with c3:
    strat_key = st.selectbox(
        "策略", list(strategies.STRATEGY_REGISTRY.keys()),
        format_func=lambda k: strategies.STRATEGY_REGISTRY[k]().name,
        key="bt_strat",
    )

c4, c5, c6 = st.columns(3)
with c4:
    cash = st.number_input("初始资金", value=1_000_000, step=100_000, key="bt_cash")
with c5:
    commission = st.number_input("佣金率", value=0.00025, format="%.5f", key="bt_comm")
with c6:
    adjust = st.selectbox("复权", ["qfq", "hfq", ""], key="bt_adjust",
                          help="qfq=前复权（默认，接近实际价）；hfq=后复权（价虚高，高价股可能买不起 1 手）")

st.subheader("策略参数")
strat_cls = strategies.STRATEGY_REGISTRY[strat_key]
params = {}
if strat_key == "ma_cross":
    params["fast_period"] = st.number_input("快线周期", value=5, key="bt_fast")
    params["slow_period"] = st.number_input("慢线周期", value=20, key="bt_slow")
elif strat_key == "macd":
    params["fast"] = st.number_input("快线EMA", value=12, key="bt_macd_f")
    params["slow"] = st.number_input("慢线EMA", value=26, key="bt_macd_s")
    params["signal"] = st.number_input("信号线", value=9, key="bt_macd_sig")
elif strat_key == "rsi":
    params["window"] = st.number_input("RSI 周期", value=14, key="bt_rsi_w")
    params["oversold"] = st.slider("超卖阈值", 10, 40, 30, key="bt_rsi_os")
    params["overbought"] = st.slider("超买阈值", 60, 90, 70, key="bt_rsi_ob")
elif strat_key == "bollinger":
    params["window"] = st.number_input("窗口", value=20, key="bt_boll_w")
    params["n_std"] = st.slider("标准差倍数", 1.0, 3.0, 2.0, 0.1, key="bt_boll_n")
elif strat_key == "dual_ma_filter":
    params["fast"] = st.number_input("快线", value=5, key="bt_dmf_f")
    params["slow"] = st.number_input("慢线", value=20, key="bt_dmf_s")
    params["vol_mult"] = st.slider("量比阈值", 1.0, 3.0, 1.5, 0.1, key="bt_dmf_v")
elif strat_key == "volatility_stop":
    params["drawdown_window"] = st.number_input("回撤窗口(天)", value=20, key="bt_vs_dw")
    params["bias_window"] = st.number_input("BIAS 窗口(天)", value=20, key="bt_vs_bw")
    params["buy_drawdown"] = st.slider("买入回撤阈值(%)", 0.0, 10.0, 3.0, 0.5, key="bt_vs_bd",
                                        help="最大回撤率 < 此值时满足买入条件之一")
    params["sell_drawdown"] = st.slider("卖出回撤阈值(%)", 0.0, 30.0, 8.0, 0.5, key="bt_vs_sd",
                                         help="最大回撤率 > 此值时满足卖出条件之一")
elif strat_key == "limit_up_pullback":
    params["limit_pct"] = st.slider("涨停阈值(%)", 5.0, 30.0, 9.5, 0.5, key="bt_lu_pct",
                                     help="主板 9.5%（捕捉 10%涨停）；创业/科创 19.5%；北交所 29.5%")
    params["pullback_days"] = st.number_input("调整天数", value=2, min_value=1, max_value=10,
                                               key="bt_lu_pd",
                                               help="涨停后调整 N 天，N 日最低点不破涨停日低点 → 买入")
    params["ma_window"] = st.number_input("卖出均线周期", value=5, min_value=1, max_value=60,
                                           key="bt_lu_ma",
                                           help="收盘跌破此周期均线 → 卖出")

if st.button("运行回测", type="primary", key="bt_run"):
    with st.spinner("加载数据 + 跑回测..."):
        try:
            df = data_loader.get_kline(code.strip(), market, adjust=adjust)
            if df.attrs.get("warning"):
                st.warning(f"日线刷新失败，本次使用旧缓存：{df.attrs['warning']}")
            if not df.empty:
                st.caption(f"股票日线实际截止：{df['date'].iloc[-1]} | 来源：{df.attrs.get('source', '未知')}")
            strat = strat_cls(**params)
            result = backtest.run_backtest(df, strat, cash=float(cash),
                                            commission=float(commission))
        except Exception as e:
            st.error(f"回测失败: {e}")
            st.stop()

        # 拉沪深300基准（仅A股；HK/US 暂未支持）
        benchmark_df = None
        benchmark_metrics = None
        benchmark_eq = None
        if market == "A":
            strat_dates = result.equity_curve["date"].astype(str)
            strat_start = strat_dates.iloc[0].replace("-", "")
            strat_end = strat_dates.iloc[-1].replace("-", "")
            try:
                benchmark_df = data_loader.get_index_kline(
                    "sh000300", start=strat_start, end=strat_end,
                )
                benchmark_metrics = backtest.compute_benchmark_metrics(
                    benchmark_df, initial_cash=float(cash),
                )
                benchmark_eq = backtest.compute_benchmark_equity_curve(
                    benchmark_df, initial_cash=float(cash),
                )
            except Exception as e:
                st.warning(f"沪深300基准拉取失败（不影响策略回测）: {e}")

    m = result.metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("年化收益(%)", m["annual_return_pct"])
    c2.metric("最大回撤(%)", m["max_drawdown_pct"])
    c3.metric("夏普比率", m["sharpe"])
    c4.metric("胜率(%)", m["win_rate_pct"])

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("初始资金", f"{m['initial_cash']:,.0f}")
    c6.metric("期末资金", f"{m['final_equity']:,.0f}")
    c7.metric("交易次数", m["num_trades"])
    pf = m["profit_factor"]
    c8.metric("盈亏比", "∞" if pf == float("inf") else pf)

    # 基准对比（沪深300 buy-and-hold）
    if benchmark_metrics is not None:
        st.subheader("基准对比（沪深300 buy-and-hold）")
        b = benchmark_metrics
        alpha = round(m["annual_return_pct"] - b["annual_return_pct"], 2)
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("基准年化(%)", b["annual_return_pct"])
        b2.metric("基准最大回撤(%)", b["max_drawdown_pct"])
        b3.metric("基准夏普", b["sharpe"])
        # alpha = 策略年化 - 基准年化；正数代表策略跑赢基准
        # 默认 delta_color="normal"：正数绿、负数红，符合直觉
        b4.metric("超额收益 alpha(%)", alpha, delta=f"{alpha:+.2f}%")

    st.subheader("资金曲线")
    ec = result.equity_curve.copy()
    ec["date"] = pd.to_datetime(ec["date"])
    fig1 = go.Figure(go.Scatter(
        x=ec["date"], y=ec["equity"],
        name="策略资金", line=dict(color="orange", width=2),
    ))
    # 叠加基准资金曲线
    if benchmark_eq is not None and not benchmark_eq.empty:
        benc = benchmark_eq.copy()
        benc["date"] = pd.to_datetime(benc["date"])
        fig1.add_trace(go.Scatter(
            x=benc["date"], y=benc["equity"],
            name="沪深300 (持有)", line=dict(color="blue", width=2, dash="dash"),
        ))
    fig1.update_layout(height=400, xaxis_title="日期", yaxis_title="资金")
    st.plotly_chart(fig1, width="stretch")

    with st.expander("查看资金曲线原始数据"):
        st.dataframe(ec, width="stretch", hide_index=True)

    st.subheader("K线 + 买卖点")
    sig = result.signals.copy()
    sig["date"] = pd.to_datetime(sig["date"])
    fig2 = make_subplots(rows=1, cols=1)
    fig2.add_trace(go.Candlestick(
        x=sig["date"], open=sig["open"], high=sig["high"],
        low=sig["low"], close=sig["close"], name="K线",
    ))
    buys = sig[sig["signal"] == 1]
    sells = sig[sig["signal"] == -1]
    if not buys.empty:
        fig2.add_trace(go.Scatter(
            x=buys["date"], y=buys["close"], mode="markers",
            marker=dict(symbol="triangle-up", size=14, color="red"),
            name="买入",
        ))
    if not sells.empty:
        fig2.add_trace(go.Scatter(
            x=sells["date"], y=sells["close"], mode="markers",
            marker=dict(symbol="triangle-down", size=14, color="green"),
            name="卖出",
        ))
    fig2.update_layout(height=500, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig2, width="stretch")

    st.subheader("交易明细")
    if result.trades.empty:
        st.info("本次回测无交易")
    else:
        st.dataframe(result.trades, width="stretch", hide_index=True)
