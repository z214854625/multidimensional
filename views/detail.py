"""个股详情页：K线 + 多指标"""
import os
import sys
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import data_loader, indicators

st.title("🔍 个股详情")

adjust_names = {"": "不复权", "qfq": "前复权", "hfq": "后复权"}
with st.form("det_query"):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        market = st.selectbox("市场", ["A", "HK", "US"], key="det_market")
    with c2:
        code = st.text_input("股票代码", value="600519", key="det_code")
    with c3:
        days = st.selectbox("时间范围", [90, 180, 365, 365 * 3], index=2, key="det_days")
    with c4:
        adjust = st.selectbox("复权", ["", "qfq", "hfq"], format_func=adjust_names.get, key="det_adjust")
    submitted = st.form_submit_button("加载行情", type="primary", key="det_load")

if submitted:
    st.session_state["det_request"] = (code.strip(), market, days, adjust)

if not st.session_state.get("det_request"):
    st.info("输入代码后点击加载行情")
    st.stop()

code, market, days, adjust = st.session_state["det_request"]
refresh = st.button("刷新行情", icon=":material/refresh:", key="det_refresh")
with st.spinner("获取单股报价..."):
    quote = data_loader.get_realtime_quote_fresh(code, market, force_refresh=refresh)

st.subheader(f"{quote.get('name') or code} {code}")
c1, c2, c3, c4 = st.columns(4)
price_label = "最新报价（不复权）"
if quote.get("cache_status") == "fallback_cache":
    price_label = "缓存参考价"
elif quote.get("quote_kind") == "daily_close":
    price_label = "日线收盘价"
price, change = quote.get("latest_price"), quote.get("change_pct")
c1.metric(price_label, f"{price:.2f}" if price is not None else "N/A")
c2.metric("涨跌幅(%)", f"{change:.2f}" if change is not None else "N/A")
st.caption(
    f"报价时间：{quote.get('quote_time') or '未知'} | "
    f"来源：{quote.get('source') or '无'} | {data_loader.quote_status(quote)}"
)
if quote.get("warning"):
    fetched = quote.get("fetched_at")
    saved_time = datetime.fromtimestamp(fetched, data_loader.CHINA_TZ).isoformat(timespec="seconds") if fetched else "未知"
    st.warning(f"报价刷新失败，非当前行情；缓存采集时间：{saved_time}。{quote['warning']}")
elif quote.get("quote_kind") == "daily_close":
    st.info("此市场当前仅取得历史日线收盘价，不是实时报价。")

with st.spinner("拉取数据并计算指标..."):
    try:
        df = data_loader.get_kline(code, market, adjust=adjust, force_refresh=refresh)
        history_info = df.attrs.copy()
        if days:
            df = df.tail(days).reset_index(drop=True)
        if df.empty:
            st.warning("未取到日线数据")
            st.stop()
        df = indicators.add_indicators(df)
    except Exception as e:
        st.error(f"获取数据失败: {e}")
        st.stop()

if df.empty:
    st.error("未取到数据，请检查代码或市场选择")
    st.stop()

c3.metric("日线条数", len(df))
history_end = str(df["date"].iloc[-1])[:10]
c4.metric("日线截止", history_end)
st.caption(
    f"日线：{adjust_names[adjust]} | 来源：{history_info.get('source', '未知')} | "
    f"成交量单位：{history_info.get('volume_unit', '未知')}"
)
if history_info.get("warning"):
    st.warning(f"日线刷新失败，展示旧缓存：{history_info['warning']}")
quote_day = str(quote.get("quote_time") or "")[:10]
if quote_day and history_end < quote_day:
    st.warning(f"报价日期为{quote_day}，日线仅截至{history_end}；缺少的日线未补造。")

st.subheader(f"K线 + 指标（{adjust_names[adjust]}）")
fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True,
    row_heights=[0.55, 0.25, 0.20],
    vertical_spacing=0.05,
    subplot_titles=("K线 + 布林带 + 均线", "MACD", "RSI"),
)

fig.add_trace(go.Candlestick(
    x=df["date"], open=df["open"], high=df["high"],
    low=df["low"], close=df["close"], name="K线",
), row=1, col=1)

for col, color, name in [
    ("boll_upper", "rgba(150,150,150,0.4)", "布林上轨"),
    ("boll_lower", "rgba(150,150,150,0.4)", "布林下轨"),
    ("ma5", "orange", "MA5"),
    ("ma20", "purple", "MA20"),
]:
    if col in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df[col], name=name,
            line=dict(color=color, width=1.2),
        ), row=1, col=1)

if "macd" in df.columns:
    fig.add_trace(go.Bar(
        x=df["date"], y=df["macd_hist"], name="MACD柱",
        marker_color=df["macd_hist"].apply(lambda v: "red" if v > 0 else "green"),
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["macd"], name="DIF",
        line=dict(color="white", width=1),
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["macd_signal"], name="DEA",
        line=dict(color="yellow", width=1),
    ), row=2, col=1)

if "rsi_14" in df.columns:
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["rsi_14"], name="RSI(14)",
        line=dict(color="cyan", width=1.2),
    ), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)

fig.update_layout(height=820, xaxis_rangeslider_visible=False)
st.plotly_chart(fig, width="stretch")

with st.expander("原始数据（末 50 行）"):
    st.dataframe(df.tail(50), width="stretch", hide_index=True)
