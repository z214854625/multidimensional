"""Sector ETF research workspace, independent of individual-stock selection."""

from datetime import date
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.etf_data import ETF_UNIVERSE, load_etf_pool
from core.etf_rotation import ACCOUNT_LABELS, CorrelationConfig, inspect_etf_coverage, run_etf_rotation
from core.factors import FactorConfig
from core.market_benchmarks import BENCHMARKS, load_saved_index_history
from core.portfolio_backtest import PortfolioConfig, report_json


COLORS = {"strategy": "#087f8c", "price_only": "#b8573b", "baseline": "#666666"}
REASONS = {
    "selected": "入选", "top_n_filled": "持仓名额已满",
    "insufficient_pair_history": "共同收益率样本不足",
    "correlation_above_ceiling": "相关性超过上限",
}
INDEX_LABELS = {"csi300": "沪深300", "csi500": "中证500"}


def pct(value):
    return "N/A" if value is None or pd.isna(value) else f"{value:.2%}"


def performance_chart(frame, field, title):
    fig = go.Figure()
    for key, label in ACCOUNT_LABELS.items():
        fig.add_trace(go.Scatter(
            x=frame.date, y=frame[f"{field}_{key}"], name=label, mode="lines",
            line={"color": COLORS[key], "width": 2},
        ))
    fig.update_layout(
        height=340, margin={"l": 8, "r": 8, "t": 40, "b": 8}, yaxis_title=title,
        legend={"orientation": "h"}, hovermode="x unified", font={"size": 12},
    )
    if field == "drawdown":
        fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")


def show_coverage_summary(coverage):
    st.caption(
        f"请求区间：{coverage['requested_start']} 至 {coverage['requested_end']} · "
        f"实际可回测：{coverage['actual_start'] or '暂无'} 至 {coverage['actual_end'] or '暂无'}"
    )
    st.caption(
        f"目标持仓 {coverage['target_holdings']} 只 · 最少有效候选 {coverage['min_universe']} 只 · "
        f"相关性窗口 {coverage['correlation_window']} 日，至少 {coverage['min_observations']} 个有效收益率样本"
    )
    if not coverage["runnable"]:
        st.error("当前区间内，满足候选数量和预热条件的历史不足两个观测交易日，不能回测。")
    elif coverage["start_limited"]:
        st.warning(
            f"历史覆盖不足，起点推迟至 {coverage['actual_start']}。"
            "此前区间未参与回测，也未计作现金持有期；结果不覆盖完整请求区间。"
        )
    if coverage["end_limited"]:
        st.warning(f"共同数据仅到 {coverage['actual_end']}，请求末段未参与回测。")


def show_coverage_details(coverage, universe):
    table = coverage["etfs"].copy()
    table.insert(1, "sector", table.code.map(lambda code: universe[code]["sector"]))
    st.dataframe(table.rename(columns={
        "code": "ETF代码", "sector": "赛道", "first_bar": "首条可用行情",
        "last_bar": "末条可用行情", "first_factor_eligible": "价格因子首次有效",
        "first_correlation_eligible": "收益率历史首次有效", "first_eligible": "首次可入选",
    }).fillna("暂无"), hide_index=True, width="stretch")
    st.caption("首条行情是本次快照的覆盖起点，不等同于已核实的上市日期。")
    st.dataframe(coverage["holding_start_dates"].rename(columns={
        "top_n": "目标持仓数量", "min_universe": "最少有效候选",
        "earliest_start": "请求区间内最早可回测日",
    }).fillna("暂无"), hide_index=True, width="stretch")


def execute_snapshot(snapshot):
    st.session_state.pop("etf_run_error", None)
    try:
        with st.spinner("计算三组对照账户"):
            indices, index_errors = {}, {}
            for key in BENCHMARKS:
                try:
                    frame, provenance = load_saved_index_history(key)
                    indices[key] = {"history": frame, "provenance": provenance}
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    index_errors[key] = str(exc)
            data = snapshot["data"]
            result = run_etf_rotation(
                data.prices, snapshot["factors"], snapshot["config"], snapshot["correlation"], indices=indices,
            )
            result.update(cache_coverage=data.coverage, provenance=data.provenance,
                          universe=data.universe, index_load_errors=index_errors)
            report = report_json(result)
        st.session_state["etf_result"] = result
        st.session_state["etf_report"] = report
        st.session_state["etf_result_inputs"] = snapshot["inputs"]
        st.session_state["etf_run_status"] = "complete"
        return True
    except (ValueError, RuntimeError, OSError) as exc:
        st.session_state["etf_run_error"] = str(exc)
        st.session_state["etf_run_status"] = "failed"
        return False


st.title("低相关赛道ETF轮动")
st.warning("探索性研究：历史低相关不保证未来分散风险，不预设稳定负相关，也不代表已证明有效。")
selected = st.multiselect(
    "研究ETF池", options=list(ETF_UNIVERSE), default=list(ETF_UNIVERSE),
    format_func=lambda code: f"{code} · {ETF_UNIVERSE[code]['sector']}",
    key="etf_codes",
)
# Immediate widget reruns invalidate an unconfirmed snapshot after any edit.
with st.container():
    a, b, c = st.columns(3)
    start = a.date_input("信号起始日期", value=date(2024, 1, 1))
    end = b.date_input("结束日期", value=date.today(), max_value=date.today())
    cash = c.number_input("初始研究资金", min_value=1000.0, value=1_000_000.0, step=100_000.0)
    a, b, c = st.columns(3)
    top_n = a.number_input("目标持仓数量", min_value=1, max_value=6, value=3)
    rebalance = b.number_input("调仓间隔（交易日）", min_value=1, max_value=120, value=20)
    window = c.selectbox("相关性窗口（交易日）", [60, 120, 250], index=1)
    a, b = st.columns(2)
    ceiling = a.slider("两两相关性上限", min_value=-1.0, max_value=1.0, value=0.60, step=0.05)
    max_weight = b.slider("单只目标权重上限（%）", 1, 100, 40)
    with st.expander("因子与费用"):
        a, b, c = st.columns(3)
        momentum = a.number_input("中期动量权重", min_value=0.0, value=1.0, step=0.1)
        reversal = b.number_input("短期反转权重", min_value=0.0, value=1.0, step=0.1)
        volatility = c.number_input("低波动权重", min_value=0.0, value=1.0, step=0.1)
        a, b, c = st.columns(3)
        commission = a.number_input("双边佣金（基点）", min_value=0.0, max_value=100.0, value=3.0)
        slippage = b.number_input("单边滑点（基点）", min_value=0.0, max_value=100.0, value=10.0)
        reserve = c.slider("目标现金下限（%）", 0, 50, 2)
    a, b = st.columns(2)
    offline = a.checkbox("仅使用ETF本地快照", value=False, key="etf_offline")
    refresh = b.checkbox("强制刷新ETF日线", value=False, key="etf_refresh")
    submitted = st.button("运行验证", type="primary", icon=":material/play_arrow:", key="etf_run")

inputs = (
    tuple(sorted(selected)), start.isoformat(), end.isoformat(), cash, top_n, rebalance,
    window, ceiling, max_weight, momentum, reversal, volatility, commission, slippage,
    reserve, offline, refresh,
)
pending = st.session_state.get("etf_pending")
if pending is not None and pending["inputs"] != inputs:
    st.session_state.pop("etf_pending")
    st.session_state.pop("etf_run_error", None)
    st.session_state["etf_run_status"] = "parameters_changed"
    st.info("参数或ETF池已变更，原历史覆盖确认已失效。")

request_failed = False
if submitted:
    st.session_state.pop("etf_pending", None)
    st.session_state.pop("etf_run_error", None)
    progress = None
    try:
        if len(selected) < max(3, top_n):
            raise ValueError("至少选择3只ETF，且数量不能少于目标持仓数。")
        if offline and refresh:
            raise ValueError("仅使用本地快照与强制刷新不能同时启用。")
        config = PortfolioConfig(
            start=start.isoformat(), end=end.isoformat(), initial_cash=float(cash),
            top_n=int(top_n), min_universe=max(3, int(top_n)), rebalance_every=int(rebalance),
            cash_reserve=reserve / 100, max_weight=max_weight / 100,
            commission=commission / 10_000, slippage=slippage / 10_000, sell_tax=0,
        )
        factors = FactorConfig(momentum_weight=momentum, reversal_weight=reversal,
                               low_volatility_weight=volatility)
        correlation = CorrelationConfig(window, math.ceil(window * 0.75), ceiling)
        config.validate()
        factors.validate()
        progress = st.progress(0, text="读取ETF行情")
        with st.spinner("检查ETF历史覆盖"):
            history_start = min(pd.Timestamp(start) - pd.Timedelta(days=550), pd.Timestamp("2022-01-01"))
            data = load_etf_pool(
                selected, start=str(history_start.date()),
                end=end.isoformat(), offline=offline, refresh=refresh,
                progress=lambda n, total, code: progress.progress((n - 1) / total, text=f"读取ETF {code}"),
            )
            coverage = inspect_etf_coverage(data.prices, factors, config, correlation)
            snapshot = {
                "data": data, "factors": factors, "config": config, "correlation": correlation,
                "coverage": coverage, "inputs": inputs,
            }
        if coverage["needs_confirmation"] or not coverage["runnable"]:
            st.session_state["etf_pending"] = snapshot
        else:
            request_failed = not execute_snapshot(snapshot)
    except (ValueError, RuntimeError, OSError) as exc:
        request_failed = True
        st.session_state["etf_run_error"] = str(exc)
        st.session_state["etf_run_status"] = "failed"
    finally:
        if progress is not None:
            progress.empty()

pending = st.session_state.get("etf_pending")
if pending is not None:
    pending_view = st.empty()
    with pending_view.container():
        st.subheader("历史覆盖检查")
        if pending["coverage"]["runnable"]:
            st.info("历史检查已完成，等待确认实际区间；尚未生成本次回测结果。")
        show_coverage_summary(pending["coverage"])
        actions = st.columns(2)
        confirm = actions[0].button(
            "按实际区间运行", key="etf_confirm", type="primary", icon=":material/play_arrow:",
            disabled=not pending["coverage"]["runnable"],
        )
        cancel = actions[1].button("取消本次验证", key="etf_cancel", icon=":material/close:")
        with st.expander("历史覆盖明细", expanded=not pending["coverage"]["runnable"]):
            show_coverage_details(pending["coverage"], pending["data"].universe)
    if cancel:
        st.session_state.pop("etf_pending")
        st.session_state.pop("etf_run_error", None)
        st.session_state["etf_run_status"] = "canceled"
        pending_view.empty()
        st.info("本次验证已取消。")
    elif confirm:
        if execute_snapshot(pending):
            st.session_state.pop("etf_pending")
            pending_view.empty()
        else:
            request_failed = True

run_error = st.session_state.get("etf_run_error")
if run_error:
    st.error(f"上次ETF验证未完成：{run_error}")
result = st.session_state.get("etf_result")
if result is None:
    if st.session_state.get("etf_pending") is None:
        st.subheader("回测状态")
        status = st.session_state.get("etf_run_status", "not_started")
        messages = {
            "not_started": "尚未运行回测，暂无验证结果。",
            "parameters_changed": "参数已变更，当前参数尚未运行回测。",
            "canceled": "本次验证已取消，尚未生成回测结果。",
            "failed": "上次验证失败，尚无可展示的回测结果。",
        }
        st.info(messages.get(status, "暂无可展示的回测结果。"))
        with st.expander("研究ETF池预览", expanded=False):
            st.dataframe(pd.DataFrame([
                {"ETF代码": code, "名称": spec["name"], "赛道": spec["sector"], "跟踪指数": spec["index"]}
                for code, spec in ETF_UNIVERSE.items() if code in selected
            ]), hide_index=True, width="stretch")
    st.stop()

meta = result["metadata"]
protocol = meta["protocol"]
universe = result["universe"]
st.divider()
st.subheader("最近一次验证结果")
if (request_failed or run_error or st.session_state.get("etf_pending") is not None
        or st.session_state.get("etf_result_inputs") != inputs):
    st.info("以下保留的是上一次成功验证的结果，并非当前参数的新结果。")
requested_start = result["data_audit"]["requested_start"]
requested_end = result["data_audit"]["requested_end"]
history = result.get("history_coverage")
st.caption(f"请求区间：{requested_start} 至 {requested_end}")
st.caption(
    f"实际回测：{meta['actual_start']} 至 {meta['actual_end']} · 池内 {len(meta['codes'])} 只ETF · "
    f"目标持仓 {protocol['portfolio']['top_n']} 只 · "
    f"窗口 {protocol['correlation']['window']} 日 · 上限 {protocol['correlation']['max_correlation']:.2f} · "
    f"数据指纹 {meta['fingerprint'][:12]}"
)
if history is not None and history["start_limited"]:
    st.warning(
        f"历史覆盖不足，实际从 {meta['actual_start']} 开始。"
        f"{requested_start} 至该日起点前未参与回测；本结果不覆盖完整请求区间。"
    )
elif history is None and requested_start and requested_start < meta["actual_start"]:
    st.warning("该历史报告的实际起点晚于请求起点，缺少逐只历史覆盖诊断；以实际回测区间为准。")
if result["data_audit"]["requested_end"] and result["data_audit"]["requested_end"] > meta["actual_end"]:
    st.warning(
        f"请求截至 {result['data_audit']['requested_end']}，共同数据仅到 {meta['actual_end']}。"
        "较新的尾段未纳入本次对照。"
    )
st.caption(
    "收益已扣设定费用；前复权研究份额，非真实整手成交。未满目标持仓的仓位保留现金。"
    "三组使用相同候选资格与调仓日；相关性约束仅作用于信号目标，实际持仓可能因未成交而偏离。"
)
st.download_button(
    "下载完整研究报告", st.session_state["etf_report"], "etf_rotation.json",
    mime="application/json", icon=":material/download:",
)
metrics = result["strategy"]["metrics"]
difference = metrics["total_return"] - result["baseline"]["metrics"]["total_return"]
a, b, c, d = st.columns(4)
a.metric("低相关轮动净收益", pct(metrics["total_return"]))
b.metric("同池等权净收益", pct(result["baseline"]["metrics"]["total_return"]))
c.metric("相对等权（百分点）", f"{difference * 100:+.2f}")
d.metric("轮动最大回撤", pct(metrics["max_drawdown"]))

performance, allocation, correlations, audit = st.tabs(["组合表现", "调仓与持仓", "相关性", "数据审计"])
with performance:
    summary = result["summary"].copy()
    summary["account"] = summary.account.map(ACCOUNT_LABELS)
    for column in ("total_return", "max_drawdown", "average_cash_weight"):
        summary[column] = summary[column].map(pct)
    summary["return_difference"] = summary.return_difference.map(lambda v: f"{v * 100:+.2f}")
    st.dataframe(summary[[
        "account", "total_return", "return_difference", "max_drawdown", "average_cash_weight", "gross_turnover",
    ]].rename(columns={
        "account": "账户", "total_return": "净收益", "return_difference": "相对等权（百分点）",
        "max_drawdown": "最大回撤", "average_cash_weight": "平均现金比例", "gross_turnover": "双边累计换手",
    }), hide_index=True, width="stretch")
    performance_chart(result["comparison"], "nav", "净值")
    performance_chart(result["comparison"], "drawdown", "回撤")
    st.subheader("市场参照")
    for key, reference in result["market_benchmarks"].items():
        if reference["status"] == "ok":
            st.write(f"{INDEX_LABELS[key]}同期价格指数收益：{pct(reference['metrics']['total_return'])}")
        else:
            st.warning(f"{INDEX_LABELS[key]}不可比较：{reference.get('error', '数据不完整')}")
    st.caption("市场参照读取已有指数快照，要求日期完全一致；价格指数不含分红再投资与交易费用。")
    yearly = result["yearly"].pivot(index="year", columns="account", values="total_return")
    st.dataframe(yearly.rename(columns=ACCOUNT_LABELS).map(pct), width="stretch")
with allocation:
    signal = st.selectbox("调仓信号日", list(reversed(result["schedule"].date.tolist())),
                          format_func=lambda value: str(pd.Timestamp(value).date()), key="etf_signal")
    row = result["schedule"].set_index("date").loc[signal]
    st.caption(f"有效候选 {row.eligible} 只 · 入选 {row.selected} 只 · 目标现金 {row.target_cash:.2%}")
    ranking = result["selections"]
    ranking = ranking[ranking.date == signal].copy()
    ranking["sector"] = ranking.code.map(lambda code: universe[code]["sector"])
    ranking["reason"] = ranking.reason.map(REASONS)
    st.dataframe(ranking[[
        "code", "sector", "rank", "score", "target_weight", "price_only_selected",
        "max_correlation_to_prior_picks", "min_pair_observations", "reason",
    ]].rename(columns={
        "code": "代码", "sector": "赛道", "rank": "因子排名", "score": "因子得分",
        "target_weight": "目标权重", "price_only_selected": "仅价格因子入选",
        "max_correlation_to_prior_picks": "与已选最大相关性",
        "min_pair_observations": "最少共同样本", "reason": "筛选结果",
    }), hide_index=True, width="stretch")
    account = st.radio("账户", list(ACCOUNT_LABELS), format_func=ACCOUNT_LABELS.get,
                       horizontal=True, key="etf_account")
    book = result[account]
    st.subheader("期末持仓")
    st.dataframe(book["holdings"][book["holdings"].date == pd.Timestamp(meta["actual_end"])],
                 hide_index=True, width="stretch")
    st.subheader("成交记录")
    st.dataframe(book["orders"], hide_index=True, width="stretch")
with correlations:
    a, b = st.columns(2)
    pair_data = result["correlations"]
    asof = a.selectbox("相关性观测日", sorted(pair_data.date.unique(), reverse=True),
                      format_func=lambda value: str(pd.Timestamp(value).date()), key="etf_corr_date")
    corr_window = b.selectbox("诊断窗口", sorted(pair_data.window.unique()),
                             index=list(sorted(pair_data.window.unique())).index(protocol["correlation"]["window"]))
    pairs = pair_data[(pair_data.date == asof) & (pair_data.window == corr_window)].copy()
    codes = meta["codes"]
    matrix = pd.DataFrame(np.nan, index=codes, columns=codes)
    for row in pairs.itertuples():
        matrix.loc[row.left, row.right] = matrix.loc[row.right, row.left] = row.correlation
    labels = [universe[code]["sector"] for code in codes]
    fig = go.Figure(go.Heatmap(
        z=matrix.to_numpy(), x=labels, y=labels, zmin=-1, zmax=1, zmid=0,
        colorscale="RdBu", reversescale=True, texttemplate="%{z:.2f}",
        hovertemplate="%{y} / %{x}<br>相关性 %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(height=420, margin={"l": 8, "r": 8, "t": 20, "b": 8})
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "日收益率 Pearson 相关性；不填补缺数。诊断窗口至少75%共同样本；空白为不适用或样本不足。"
        "下跌阶段为全池均有有效收益且当日等权平均收益小于0的日期，至少10个样本，不用于择时。"
    )
    pairs["left"] = pairs.left.map(lambda code: universe[code]["sector"])
    pairs["right"] = pairs.right.map(lambda code: universe[code]["sector"])
    st.dataframe(pairs[[
        "left", "right", "observations", "correlation", "down_observations", "down_correlation",
    ]].rename(columns={
        "left": "赛道一", "right": "赛道二", "observations": "共同样本", "correlation": "相关性",
        "down_observations": "下跌样本", "down_correlation": "下跌阶段相关性",
    }), hide_index=True, width="stretch")
with audit:
    if history is not None:
        st.subheader("历史覆盖")
        show_coverage_summary(history)
        show_coverage_details(history, universe)
    st.dataframe(result["cache_coverage"], hide_index=True, width="stretch")
    st.dataframe(result["data_audit"]["coverage"], hide_index=True, width="stretch")
    st.dataframe(result["data_audit"]["gaps"], hide_index=True, width="stretch")
    with st.expander("逐日候选资格"):
        st.dataframe(result["eligibility"].rename(columns={
            "date": "日期", "code": "代码", "eligible": "有效候选",
            "factor_eligible": "价格因子有效", "correlation_history_ok": "收益率样本与方差有效",
        }), hide_index=True, width="stretch")
    for code, provenance in result["provenance"].items():
        if provenance["cache_status"] == "fallback_cache":
            st.warning(f"{code} 在线刷新失败，使用原始时间为 {provenance['retrieved_at']} 的快照。")
        with st.expander(f"{code} · {universe[code]['name']}"):
            st.json(provenance, expanded=False)
    stale = {ACCOUNT_LABELS[key]: result[key]["metrics"]["stale_valuation_days"] for key in ACCOUNT_LABELS}
    st.write("持仓缺价估值天数", stale)
    st.warning(
        "固定现存ETF池存在选择与幸存者偏差；未验证历史成份重叠、真实买卖价差、容量及公司行为。"
        "现金不计息，期末不强制清仓。调整价格并非真实成交价格；这些结果不能作为稳定超额收益的证据。"
    )
    st.json({"协议": protocol, "账户核对": result["account_audits"],
             "数据指纹": meta["fingerprint"], "协议指纹": meta["protocol_fingerprint"]}, expanded=False)
