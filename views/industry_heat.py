"""行业热度扫描页面。"""

from datetime import date, timedelta
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.industry_heat import (
    add_industry_heat_score,
    fetch_industry_catalog,
    load_industry_heat_data,
)


STAGE_ORDER = ["启动期", "主升期", "扩散期", "过热期", "退潮期", "观察期"]
STAGE_COLORS = {
    "启动期": "#087f8c",
    "主升期": "#198754",
    "扩散期": "#4263a8",
    "过热期": "#bd4f3b",
    "退潮期": "#6c757d",
    "观察期": "#999999",
}


def _pct(value):
    return "N/A" if value is None or pd.isna(value) else f"{value:.2%}"


def _load_catalog():
    if "industry_heat_catalog" not in st.session_state:
        try:
            st.session_state["industry_heat_catalog"] = fetch_industry_catalog()
        except Exception as exc:
            st.error(f"行业目录加载失败：{exc}")
            st.stop()
    return st.session_state["industry_heat_catalog"]


st.title("行业热度追踪")
st.caption(
    "收盘后计算行业趋势、市场广度、成交资金、涨停扩散和阶段标签；"
    "结果最早从下一交易日使用。"
)

if "industry_heat_catalog" not in st.session_state:
    st.info("点击下方按钮加载行业目录。首次加载需要访问 AkShare 数据源。")
    if st.button("加载行业目录", type="primary", key="industry_heat_load_catalog"):
        with st.spinner("正在加载行业目录..."):
            _load_catalog()
        st.rerun()
    st.stop()

catalog = st.session_state["industry_heat_catalog"]
if catalog.empty:
    st.warning("行业目录为空，请重新加载。")
    if st.button("重新加载行业目录", key="industry_heat_reload_catalog"):
        st.session_state.pop("industry_heat_catalog", None)
        st.rerun()
    st.stop()

options = catalog["industry"].tolist()
default_industries = options[: min(5, len(options))]
with st.form("industry_heat_parameters"):
    selected_names = st.multiselect(
        "行业",
        options,
        default=default_industries,
        key="industry_heat_selected",
    )
    col1, col2, col3 = st.columns(3)
    end_default = date.today()
    start_default = end_default - timedelta(days=365)
    start = col1.date_input("开始日期", value=start_default, key="industry_heat_start")
    end = col2.date_input("结束日期", value=end_default, key="industry_heat_end")
    max_members = col3.number_input(
        "每个行业成分股样本数",
        min_value=2,
        max_value=100,
        value=20,
        step=1,
        key="industry_heat_max_members",
    )
    benchmark = st.selectbox(
        "基准指数",
        options=[("sh000300", "沪深300"), ("sh000905", "中证500")],
        format_func=lambda item: item[1],
        key="industry_heat_benchmark",
    )
    submitted = st.form_submit_button(
        "运行行业扫描",
        type="primary",
        icon=":material/play_arrow:",
    )

if submitted:
    if not selected_names:
        st.error("至少选择一个行业。")
    elif start > end:
        st.error("开始日期不能晚于结束日期。")
    else:
        selected = catalog[catalog.industry.isin(selected_names)]
        try:
            with st.spinner("正在获取行业和成分股数据..."):
                industry_daily, member_daily, benchmark_daily, warnings = (
                    load_industry_heat_data(
                        selected.to_dict("records"),
                        start,
                        end,
                        max_members=int(max_members),
                        benchmark_symbol=benchmark[0],
                    )
                )
                result = add_industry_heat_score(
                    industry_daily, member_daily, benchmark_daily
                )
            st.session_state["industry_heat_result"] = result
            st.session_state["industry_heat_warnings"] = warnings
        except Exception as exc:
            st.error(f"行业扫描失败：{exc}")

result = st.session_state.get("industry_heat_result")
if result is None:
    st.info("设置参数后点击“运行行业扫描”。")
    st.stop()

warnings = st.session_state.get("industry_heat_warnings", [])
for warning in warnings[:10]:
    st.warning(warning)
if len(warnings) > 10:
    st.caption(f"另有 {len(warnings) - 10} 条成分股数据告警未展开。")

latest_date = result["date"].max()
latest = result[result["date"] == latest_date].copy()
latest = latest.sort_values("heat_score", ascending=False)

col1, col2, col3, col4 = st.columns(4)
col1.metric("数据日期", str(pd.Timestamp(latest_date).date()))
col2.metric("行业数量", f"{latest.industry.nunique()}")
col3.metric("最高热度", _pct(latest.heat_score.max()))
col4.metric("主升/扩散行业", str(latest.stage.isin(["主升期", "扩散期"]).sum()))

display_columns = [
    "industry", "heat_score", "stage", "trend_score", "breadth_score",
    "flow_score", "diffusion_score", "fundamental_score", "crowding_score",
    "ret20", "ret60", "breadth20", "breadth60", "amount_ratio",
    "signal_date",
]
display = latest[[column for column in display_columns if column in latest]].copy()
display = display.rename(columns={
    "industry": "行业",
    "heat_score": "热度分",
    "stage": "阶段",
    "trend_score": "趋势分",
    "breadth_score": "广度分",
    "flow_score": "成交资金分",
    "diffusion_score": "涨停扩散分",
    "fundamental_score": "基本面预期分",
    "crowding_score": "估值拥挤度",
    "ret20": "20日收益",
    "ret60": "60日收益",
    "breadth20": "站上MA20",
    "breadth60": "站上MA60",
    "amount_ratio": "成交额/20日均值",
    "signal_date": "可用信号日",
})
for column in [
    "热度分", "趋势分", "广度分", "成交资金分", "涨停扩散分",
    "基本面预期分", "估值拥挤度", "20日收益", "60日收益",
    "站上MA20", "站上MA60",
]:
    if column in display:
        display[column] = display[column].map(_pct)
if "成交额/20日均值" in display:
    display["成交额/20日均值"] = display["成交额/20日均值"].map(
        lambda value: "N/A" if pd.isna(value) else f"{value:.2f}x"
    )
st.dataframe(display, width="stretch", hide_index=True)

history = result[result["industry"].isin(latest.industry)].copy()
fig = px.line(
    history,
    x="date",
    y="heat_score",
    color="industry",
    title="行业热度变化",
    labels={"date": "日期", "heat_score": "热度分", "industry": "行业"},
)
fig.update_layout(height=360, margin={"l": 8, "r": 8, "t": 42, "b": 8})
fig.update_yaxes(range=[0, 1], tickformat=".0%")
st.plotly_chart(fig, width="stretch")

stage_frame = latest.copy()
stage_frame["stage"] = pd.Categorical(
    stage_frame["stage"], categories=STAGE_ORDER, ordered=True
)
stage_frame = stage_frame.sort_values(["stage", "heat_score"])
fig = px.bar(
    stage_frame,
    x="heat_score",
    y="industry",
    color="stage",
    orientation="h",
    color_discrete_map=STAGE_COLORS,
    title="最新行业阶段与热度",
    labels={"heat_score": "热度分", "industry": "行业", "stage": "阶段"},
)
fig.update_layout(height=max(300, len(stage_frame) * 32), margin={"l": 8, "r": 8, "t": 42, "b": 8})
fig.update_xaxes(range=[0, 1], tickformat=".0%")
st.plotly_chart(fig, width="stretch")

csv = latest.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "下载行业热度结果",
    data=csv,
    file_name=f"industry_heat_{pd.Timestamp(latest_date).date()}.csv",
    mime="text/csv",
    icon=":material/download:",
)
