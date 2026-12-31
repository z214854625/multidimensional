"""趋势走势与多策略触发评分。"""
import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import data_loader, trend_scorer

st.title("技术信号汇总")

with st.form("tr_query"):
    c1, c2 = st.columns([1, 3])
    market = c1.selectbox("市场", ["A", "HK", "US"], key="tr_market")
    code = c2.text_input("股票代码", value="600519", key="tr_code")
    force_refresh = st.checkbox("强制刷新日线", key="tr_force_refresh")
    submitted = st.form_submit_button("一键评分", type="primary", key="tr_run")

if submitted:
    with st.spinner("获取日线并计算走势..."):
        try:
            if not code.strip():
                raise ValueError("请输入股票代码")
            df = data_loader.get_kline(
                code.strip(), market, adjust="qfq", force_refresh=force_refresh,
            )
            if df.empty:
                raise ValueError("未取得日线数据")
            result = trend_scorer.score_trend(df)
            st.session_state["tr_snapshot"] = {
                "code": code.strip(), "market": market, "result": result,
                "provenance": df.attrs.copy(),
            }
            st.session_state.pop("tr_load_error", None)
        except Exception as exc:
            st.session_state["tr_load_error"] = f"{market} {code.strip()} 查询失败: {exc}"

if st.session_state.get("tr_load_error"):
    st.error(st.session_state["tr_load_error"])

snapshot = st.session_state.get("tr_snapshot")
if snapshot is None:
    st.stop()

result = snapshot["result"]
history = result["history"]
provenance = snapshot["provenance"]
st.subheader(f"{snapshot['market']} · {snapshot['code']}")
if st.session_state.get("tr_load_error"):
    st.warning("以下保留上次成功查询的结果。")
if provenance.get("warning"):
    st.warning(f"日线刷新失败，本次使用旧缓存：{provenance['warning']}")
st.caption(
    f"股票日线实际截止：{history.date.iloc[-1]} | 来源：{provenance.get('source', '未知')} | "
    f"前复权 | {len(history)}个交易日"
)

last = history.iloc[-1]
daily_change = (last.close / history.close.iloc[-2] - 1) * 100 if len(history) > 1 else None
change_20 = (last.close / history.close.iloc[-21] - 1) * 100 if len(history) > 20 else None
c1, c2, c3, c4 = st.columns(4)
c1.metric("日线收盘（前复权）", f"{last.close:.2f}", f"{daily_change:+.2f}%" if daily_change is not None else None)
c2.metric("均线结构", result["ma_structure"])
score = result["score"]
score_label = f"{score:+.2f} / {result['max_score']:.1f}" if score is not None else "N/A"
c3.metric("当日触发评分", score_label)
c4.metric("20日涨跌幅", f"{change_20:+.2f}%" if change_20 is not None else "N/A")
st.caption(f"当日信号：{result['verdict']} | 有效策略：{result['valid_strategies']}/{result['strategy_count']}")

if result["status"] == "insufficient":
    st.warning(f"当前仅{len(history)}条日线，综合评分需要至少{result['min_bars']}条；暂不计算评分。")
elif result["warnings"]:
    for warning in result["warnings"]:
        st.warning(warning)

st.subheader("价格趋势")
window_label = st.segmented_control(
    "显示区间", ["近60日", "近120日", "近250日", "全部"],
    default="近120日", key="tr_window",
) or "近120日"
c1, c2 = st.columns(2)
chart_mode = c1.segmented_control("价格图", ["收盘线", "K线"], default="收盘线", key="tr_chart_mode") or "收盘线"
show_signals = c2.checkbox("信号标记", value=True, key="tr_show_signals")
selected_ma = st.multiselect("均线", ["MA5", "MA20", "MA60"], default=["MA5", "MA20", "MA60"], key="tr_ma")
window = {"近60日": 60, "近120日": 120, "近250日": 250, "全部": len(history)}[window_label]
visible = history.tail(window)

price_fig = go.Figure()
if chart_mode == "K线":
    price_fig.add_trace(go.Candlestick(
        x=visible.date.tolist(), open=visible.open.tolist(), high=visible.high.tolist(),
        low=visible.low.tolist(), close=visible.close.tolist(), name="K线",
        increasing_line_color="#c83e45", decreasing_line_color="#16836b",
    ))
else:
    price_fig.add_trace(go.Scatter(
        x=visible.date.tolist(), y=visible.close.tolist(),
        mode="lines+markers" if len(visible) == 1 else "lines", name="收盘价",
        line=dict(color="#3b70b5", width=2),
    ))
for name, color in [("MA5", "#b58017"), ("MA20", "#16836b"), ("MA60", "#9460a8")]:
    if name in selected_ma:
        price_fig.add_trace(go.Scatter(
            x=visible.date.tolist(), y=visible[name.lower()].tolist(),
            name=name, mode="lines", connectgaps=False,
            line=dict(color=color, width=1.5),
        ))
if show_signals:
    for mask, name, color, symbol in [
        (visible.score.ge(2), "偏多触发", "#c83e45", "triangle-up"),
        (visible.score.le(-2), "偏空触发", "#16836b", "triangle-down"),
    ]:
        points = visible[mask]
        if not points.empty:
            price_fig.add_trace(go.Scatter(
                x=points.date.tolist(), y=points.close.tolist(), mode="markers", name=name,
                marker=dict(color=color, symbol=symbol, size=10),
                customdata=points.score.tolist(),
                hovertemplate="%{x}<br>收盘 %{y:.2f}<br>触发评分 %{customdata:.2f}<extra></extra>",
            ))
price_fig.update_layout(
    height=470, margin=dict(l=20, r=20, t=55, b=30), hovermode="x unified",
    legend=dict(orientation="h", x=0, y=1.12), xaxis_rangeslider_visible=False,
    yaxis_title="前复权价格", uirevision=f"{snapshot['market']}:{snapshot['code']}:{window_label}:{chart_mode}",
)
st.plotly_chart(price_fig, width="stretch", key="tr_price_chart")

st.subheader("历史触发评分")
if visible.score.notna().any():
    score_fig = go.Figure(go.Scatter(
        x=visible.date.tolist(), y=visible.score.tolist(),
        mode="lines+markers" if visible.score.notna().sum() == 1 else "lines",
        name="每日触发评分", connectgaps=False, line=dict(color="#3b70b5", width=1.7),
    ))
    score_fig.add_hline(y=2, line_dash="dot", line_color="#c83e45")
    score_fig.add_hline(y=-2, line_dash="dot", line_color="#16836b")
    score_fig.add_hline(y=0, line_color="#999999", line_width=1)
    score_fig.update_layout(
        height=235, margin=dict(l=20, r=20, t=15, b=30),
        yaxis=dict(title="触发评分", range=[-result["max_score"] - 0.2, result["max_score"] + 0.2]),
        hovermode="x unified",
    )
    st.plotly_chart(score_fig, width="stretch", key="tr_score_chart")
elif result["status"] == "partial":
    st.info("部分策略计算失败，暂不展示综合评分曲线。")
else:
    st.info("当前数据不足以生成完整的历史评分。")

st.subheader("策略明细")
if result["breakdown"]:
    bdf = pd.DataFrame(result["breakdown"])
    bdf["vote_label"] = bdf.vote.map({1: "偏多触发", -1: "偏空触发", 0: "未触发"}).fillna("计算失败")
    bdf["last_signal_label"] = bdf.last_signal.map({1: "偏多触发", -1: "偏空触发"}).fillna("无")
    disp = bdf[[
        "strategy", "vote_label", "weight", "contribution", "reason", "last_signal_date", "last_signal_label",
    ]].rename(columns={
        "strategy": "策略", "vote_label": "当日信号", "weight": "权重", "contribution": "当日贡献",
        "reason": "当日依据", "last_signal_date": "最近触发日期", "last_signal_label": "最近触发方向",
    })
    st.dataframe(disp, width="stretch", hide_index=True)

with st.expander("走势数据"):
    export = visible[["date", "close", "ma5", "ma20", "ma60", "score"]].rename(columns={
        "date": "日期", "close": "前复权收盘", "ma5": "MA5", "ma20": "MA20", "ma60": "MA60", "score": "触发评分",
    })
    st.dataframe(export, width="stretch", hide_index=True)
    st.download_button(
        "下载走势数据", data=export.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"trend_{snapshot['market']}_{snapshot['code']}.csv", mime="text/csv",
        icon=":material/download:", key="tr_download",
    )

st.caption("日线技术信号，不是实时报价或未来走势预测；无新触发不代表没有趋势。")
