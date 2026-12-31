"""多因子组合验证。"""

from datetime import date
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.factors import FactorConfig
from core.market_benchmarks import add_market_benchmarks
from core.portfolio_backtest import PortfolioConfig, report_json, run_validation
from core.research_data import cache_inventory, load_cached_prices


FACTOR_LABELS = {
    "momentum": "中期动量", "reversal": "短期反转",
    "low_volatility": "低波动", "score": "综合得分",
}
INDEX_LABELS = {"csi300": "沪深300", "csi500": "中证500"}
INDEX_COLORS = {"csi300": "#4263a8", "csi500": "#947119"}


def percentage(value):
    return "N/A" if value is None or pd.isna(value) else f"{value:.2%}"


def points(value):
    return "N/A" if value is None or pd.isna(value) else f"{value * 100:+.2f}"


def line_chart(frame, series, y_title, percent=False, reference=None):
    fig = go.Figure()
    for column, label, color in series:
        fig.add_trace(go.Scatter(
            x=frame["date"], y=frame[column], name=label, mode="lines",
            line={"color": color, "width": 2},
        ))
    if reference is not None:
        fig.add_hline(y=reference, line_width=1, line_dash="dot", line_color="#888888")
    fig.update_layout(
        height=350, margin={"l": 8, "r": 8, "t": 30, "b": 8},
        yaxis_title=y_title, legend={"orientation": "h", "y": 1.15},
        hovermode="x unified", font={"size": 12},
    )
    if percent:
        fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")


st.title("多因子组合验证")
try:
    inventory = cache_inventory()
except (ValueError, OSError, sqlite3.Error) as exc:
    st.error(f"历史缓存不可用：{exc}")
    st.stop()
if inventory.empty:
    st.warning("没有可用的 A 股复权历史行情。")
    st.stop()

names = inventory.drop_duplicates("code").set_index("code")["name"].to_dict()
codes = sorted(names)
first_date = pd.Timestamp(inventory.first_date.min()).date()
last_date = pd.Timestamp(inventory.last_date.max()).date()
st.warning(
    f"固定缓存股票池：{len(codes)} 只 A 股；历史数据截止 {last_date}。"
    "存在样本选择和幸存者偏差，不是全市场回测，也不是独立样本外收益验证。"
)
selected = st.multiselect(
    "研究股票池", codes, default=codes,
    format_func=lambda code: f"{code} · {names[code]}", key="mf_codes",
)
default_start = max(first_date, date(2024, 1, 1)) if last_date > date(2024, 1, 1) else first_date
with st.form("mf_parameters"):
    col1, col2, col3 = st.columns(3)
    start = col1.date_input("信号起始日期", value=default_start, min_value=first_date, max_value=last_date)
    end = col2.date_input("结束日期", value=last_date, min_value=first_date, max_value=date.today())
    cash = col3.number_input("初始研究资金", min_value=1_000.0, value=1_000_000.0, step=100_000.0)
    col1, col2, col3 = st.columns(3)
    top_n = col1.number_input("持仓数量 Top N", min_value=1, max_value=max(1, len(selected)), value=min(3, max(1, len(selected))))
    rebalance = col2.number_input("调仓间隔（交易日）", min_value=1, max_value=120, value=20)
    min_universe = col3.number_input("最小有效横截面", min_value=3, max_value=max(3, len(selected)), value=max(3, int(top_n)))
    col1, col2, col3 = st.columns(3)
    momentum_weight = col1.number_input("中期动量权重", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    reversal_weight = col2.number_input("短期反转权重", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    low_vol_weight = col3.number_input("低波动权重", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    col1, col2 = st.columns(2)
    primary_benchmark = col1.selectbox(
        "市场主参照", list(INDEX_LABELS), format_func=INDEX_LABELS.get, key="mf_primary_benchmark",
    )
    market_enabled = col2.checkbox("加载沪深300与中证500", value=True, key="mf_market_enabled")
    with st.expander("窗口、费用与组合约束"):
        col1, col2, col3, col4 = st.columns(4)
        momentum_window = col1.number_input("动量窗口", min_value=2, max_value=504, value=63)
        momentum_skip = col2.number_input("动量剔除最近天数", min_value=0, max_value=126, value=5)
        reversal_window = col3.number_input("反转窗口", min_value=1, max_value=60, value=5)
        volatility_window = col4.number_input("波动率窗口", min_value=2, max_value=252, value=20)
        col1, col2, col3 = st.columns(3)
        commission = col1.number_input("双边佣金（基点）", min_value=0.0, max_value=100.0, value=3.0, step=1.0)
        sell_tax = col2.number_input("额外卖出费用（基点）", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
        slippage = col3.number_input("单边滑点（基点）", min_value=0.0, max_value=100.0, value=10.0, step=1.0)
        col1, col2 = st.columns(2)
        cash_reserve = col1.slider("目标现金下限（%）", 0, 50, 2)
        max_weight = col2.slider("单股目标权重上限（%）", 1, 100, 100)
        block_one_price = st.checkbox("阻止一字 K 线成交", value=True)
    submitted = st.form_submit_button("运行验证", type="primary", icon=":material/play_arrow:")

if submitted:
    try:
        with st.spinner("计算组合与市场参照…"):
            snapshot = load_cached_prices(selected)
            factor_config = FactorConfig(
                momentum_window=int(momentum_window), momentum_skip=int(momentum_skip),
                reversal_window=int(reversal_window), volatility_window=int(volatility_window),
                momentum_weight=momentum_weight, reversal_weight=reversal_weight,
                low_volatility_weight=low_vol_weight,
            )
            portfolio_config = PortfolioConfig(
                start=start.isoformat(), end=end.isoformat(), initial_cash=float(cash),
                top_n=int(top_n), rebalance_every=int(rebalance), min_universe=int(min_universe),
                cash_reserve=cash_reserve / 100, max_weight=max_weight / 100,
                commission=commission / 10_000, sell_tax=sell_tax / 10_000,
                slippage=slippage / 10_000, block_one_price=block_one_price,
            )
            result = run_validation(snapshot.prices, factor_config, portfolio_config)
            result["cache_coverage"] = snapshot.coverage
            result = add_market_benchmarks(result, primary=primary_benchmark, enabled=market_enabled)
            st.session_state["mf_result"] = result
            st.session_state["mf_report"] = report_json(result)
    except (ValueError, OSError, sqlite3.Error) as exc:
        st.error(f"验证未运行：{exc}")

result = st.session_state.get("mf_result")
if result is None:
    st.dataframe(
        inventory.rename(columns={"code": "代码", "name": "名称", "adjust": "复权", "rows": "行数",
                                  "first_date": "首日", "last_date": "末日"}),
        width="stretch", hide_index=True,
    )
    st.stop()

meta = result["metadata"]
st.divider()
st.subheader("最近一次验证结果")
st.caption(
    f"{meta['actual_start']} 至 {meta['actual_end']} · {len(meta['codes'])} 只 · "
    f"Top {meta['portfolio']['top_n']} · 每 {meta['portfolio']['rebalance_every']} 个交易日 · "
    f"数据指纹 {meta['fingerprint'][:12]}"
)
cache_ends = pd.to_datetime(result["cache_coverage"].last_date)
lagging = cache_ends < pd.Timestamp(meta["actual_end"])
if lagging.any():
    st.warning(
        f"股票缓存末日不齐：{int(lagging.sum())} 只股票的行情早于本次结束日，"
        f"最早截止 {cache_ends.min().date()}。末段收益包含旧价格估值，不代表这些股票已更新至 {meta['actual_end']}。"
    )
st.download_button(
    "下载完整研究报告", data=st.session_state["mf_report"], file_name="multifactor_validation.json",
    mime="application/json", icon=":material/download:",
)
strategy_metrics = result["strategy"]["metrics"]
baseline_metrics = result["baseline"]["metrics"]
references = result.get("market_benchmarks", {})
primary_key = meta.get("benchmark_policy", {}).get("primary_market_reference", "csi300")
primary_name = INDEX_LABELS[primary_key]
primary_metrics = references.get(primary_key, {}).get("metrics") or {}
col1, col2, col3, col4 = st.columns(4)
col1.metric("组合累计收益", percentage(strategy_metrics["total_return"]))
col2.metric(f"{primary_name}累计收益", percentage(primary_metrics.get("total_return")))
col3.metric(f"相对{primary_name}（百分点）", points(primary_metrics.get("total_return_difference")))
col4.metric("组合最大回撤", percentage(strategy_metrics["max_drawdown"]))
st.caption("复权价格 / 小数研究份额；收盘确定目标，下一交易日开盘撮合。收益已扣设定费用，期末持仓未清算。")
st.caption("指数为人民币价格指数，不含股息再投资、交易费用或基金跟踪误差；与复权股票并非严格同分红口径。收益差不是风险调整 alpha。")
for key, reference in references.items():
    if reference["status"] == "unavailable":
        detail = reference.get("coverage")
        if detail:
            reason = (
                f"指数缺少 {detail['missing_sessions']} 个组合估值日，"
                f"组合日历缺少 {detail['extra_index_sessions']} 个指数交易日"
            )
        else:
            reason = reference.get("error", "行情不可用")
        st.warning(f"{INDEX_LABELS[key]}不可比较：{reason}。未填补数据或缩短比较区间。")
    elif reference["status"] == "disabled":
        st.info(f"{INDEX_LABELS[key]}未加载。")
    provenance = reference.get("provenance", {})
    if provenance.get("cache_status") == "fallback_cache":
        st.warning(f"{INDEX_LABELS[key]}在线拉取失败，使用 {provenance['retrieved_at']} 保存的指数快照。")
    elif provenance.get("warnings"):
        st.warning(f"{INDEX_LABELS[key]}数据提示：{' '.join(provenance['warnings'])}")
if not references:
    st.info("上次结果尚无市场指数数据。")
if strategy_metrics["stale_valuation_days"] or baseline_metrics["stale_valuation_days"]:
    st.warning(
        f"持仓缺价、沿用旧收盘价的天数：组合 {strategy_metrics['stale_valuation_days']}，"
        f"同池等权 {baseline_metrics['stale_valuation_days']}。可能低估回撤。"
    )

performance, diagnostics, holdings, orders, coverage = st.tabs(["组合表现", "因子检验", "排名与持仓", "成交流水", "数据与假设"])
with performance:
    comparison = result["comparison"].copy()
    nav_series = [
        ("nav_strategy", "多因子组合", "#087f8c"),
        ("nav_baseline", "同池等权", "#bd4f3b"),
    ]
    drawdown_series = [
        ("drawdown_strategy", "组合回撤", "#087f8c"),
        ("drawdown_baseline", "同池等权回撤", "#bd4f3b"),
    ]
    benchmark_rows = [{
        "参照": "同池等权", "用途": "选股对照", "状态": "可比较",
        "累计收益": percentage(baseline_metrics["total_return"]),
        "年化收益": percentage(baseline_metrics["annual_return"]),
        "最大回撤": percentage(baseline_metrics["max_drawdown"]),
        "组合收益差（百分点）": points(result["comparison_metrics"]["total_return_difference"]),
    }]
    for key, reference in references.items():
        metrics = reference.get("metrics") or {}
        benchmark_rows.append({
            "参照": f"{INDEX_LABELS[key]} ({reference['code']})",
            "用途": "市场主参照" if key == primary_key else "市场辅助参照",
            "状态": {"ok": "可比较", "disabled": "未加载", "unavailable": "不可比较"}[reference["status"]],
            "累计收益": percentage(metrics.get("total_return")),
            "年化收益": percentage(metrics.get("annual_return")),
            "最大回撤": percentage(metrics.get("max_drawdown")),
            "组合收益差（百分点）": points(metrics.get("total_return_difference")),
        })
        if reference["status"] == "ok":
            comparison = comparison.merge(
                reference["curve"][["date", "nav", "drawdown"]].rename(
                    columns={"nav": f"nav_{key}", "drawdown": f"drawdown_{key}"},
                ), on="date", validate="one_to_one",
            )
            nav_series.append((f"nav_{key}", INDEX_LABELS[key], INDEX_COLORS[key]))
            drawdown_series.append((f"drawdown_{key}", f"{INDEX_LABELS[key]}回撤", INDEX_COLORS[key]))
    st.dataframe(pd.DataFrame(benchmark_rows), hide_index=True, width="stretch")
    line_chart(comparison, nav_series, "净值")
    line_chart(comparison, drawdown_series, "回撤", percent=True)
    metrics_rows = []
    for label, key in [
        ("年化收益（252 日）", "annual_return"), ("最大回撤", "max_drawdown"),
        ("夏普比率（零无风险利率）", "sharpe_zero_rf"),
        ("双边累计换手", "gross_turnover"), ("佣金及卖出费用", "commission_and_tax"),
        ("滑点成本", "slippage_cost"), ("期末权益", "final_equity"),
    ]:
        values = [strategy_metrics[key], baseline_metrics[key]]
        formatted = [
            percentage(value) if key in ("annual_return", "max_drawdown") else (
                "N/A" if value is None else f"{value:,.3f}"
            ) for value in values
        ]
        metrics_rows.append({"指标": label, "组合": formatted[0], "同池等权": formatted[1]})
    st.dataframe(pd.DataFrame(metrics_rows), hide_index=True, width="stretch")
    yearly = result["yearly"].copy()
    for column in ("strategy_return", "baseline_return"):
        yearly[column] = yearly[column].map(percentage)
    yearly["return_difference"] = yearly.return_difference.map(points)
    for key, reference in references.items():
        if reference["status"] == "ok":
            index_yearly = reference["yearly"][["year", "benchmark_return", "return_difference"]].copy()
            index_yearly["benchmark_return"] = index_yearly.benchmark_return.map(percentage)
            index_yearly["return_difference"] = index_yearly.return_difference.map(points)
            yearly = yearly.merge(index_yearly.rename(columns={
                "benchmark_return": f"{INDEX_LABELS[key]}收益",
                "return_difference": f"相对{INDEX_LABELS[key]}（百分点）",
            }), on="year", validate="one_to_one")
    st.subheader("分年度表现")
    st.dataframe(yearly.rename(columns={
        "year": "年份", "sessions": "交易日", "strategy_return": "组合收益",
        "baseline_return": "同池等权收益", "return_difference": "相对同池等权（百分点）",
    }), hide_index=True, width="stretch")
with diagnostics:
    diagnostic = result["diagnostics"]
    st.caption(
        f"标签：信号次日开盘至其后第 {meta['portfolio']['rebalance_every']} 个交易日开盘收益，"
        "未扣费用。IC_IR 为 IC 均值 / 标准差，不年化；分组 3 为最高分。"
    )
    summary = diagnostic["ic_summary"].copy()
    summary["factor"] = summary.factor.map(FACTOR_LABELS)
    st.dataframe(summary.rename(columns={
        "factor": "因子", "count": "有效期数", "mean": "平均 RankIC",
        "std": "IC 标准差", "ic_ir": "IC_IR",
    }), hide_index=True, width="stretch")
    ic = diagnostic["ic"]
    score_ic = ic[ic.factor == "score"]
    if not score_ic.empty:
        line_chart(score_ic, [("rank_ic", "综合得分 RankIC", "#087f8c")], "RankIC", reference=0)
    groups = diagnostic["groups"]
    if not groups.empty:
        averages = groups.groupby("group").forward_return.mean()
        fig = go.Figure(go.Bar(
            x=[f"分组 {group}" for group in averages.index], y=averages,
            marker_color=["#bd4f3b", "#777777", "#087f8c"],
        ))
        fig.update_layout(height=300, yaxis_title="平均单期毛收益", margin={"t": 20})
        fig.update_yaxes(tickformat=".1%")
        st.plotly_chart(fig, width="stretch")
    st.dataframe(diagnostic["label_coverage"].rename(columns={
        "date": "信号日期", "candidates": "候选数", "labeled": "有效标签数", "label_coverage": "标签覆盖率",
    }), hide_index=True, width="stretch")
with holdings:
    selections = result["selections"]
    signal_date = st.selectbox(
        "信号日期", sorted(selections.date.unique(), reverse=True),
        format_func=lambda value: str(pd.Timestamp(value).date()),
    )
    ranking = selections[selections.date == signal_date].copy()
    ranking["name"] = ranking.code.map(names)
    columns = ["code", "name", "rank", "selected", "target_weight", "score", *FACTOR_LABELS.keys()]
    columns = list(dict.fromkeys(columns))
    st.dataframe(ranking[columns].rename(columns={
        "code": "代码", "name": "名称", "rank": "排名", "selected": "入选",
        "target_weight": "目标权重", **FACTOR_LABELS,
    }), hide_index=True, width="stretch")
    st.subheader("期末实际研究持仓")
    held = result["strategy"]["holdings"]
    last = held[held.date == pd.Timestamp(meta["actual_end"])].copy()
    st.dataframe(last.rename(columns={
        "date": "日期", "code": "代码", "units": "复权研究份额", "close": "复权收盘价",
        "value": "市值", "weight": "权重", "observed": "当日有报价",
    }), hide_index=True, width="stretch")
with orders:
    account = st.radio("账户", ["多因子组合", "同池等权"], horizontal=True)
    book = result["strategy" if account == "多因子组合" else "baseline"]
    ledger = book["orders"].copy()
    failed_only = st.checkbox("仅未成交", value=False)
    if failed_only:
        ledger = ledger[ledger.status != "Completed"]
    ledger["status"] = ledger.status.replace({"Completed": "已成交", "Blocked": "已阻止"})
    ledger["side"] = ledger.side.replace({"buy": "买入", "sell": "卖出"})
    ledger["reason"] = ledger.reason.replace({
        "missing_bar_zero_volume_or_one_price": "缺数 / 零成交量 / 一字 K 线",
        "insufficient_cash": "可用现金不足",
    })
    st.dataframe(ledger.rename(columns={
        "signal_date": "信号日", "date": "成交尝试日", "code": "代码", "side": "方向",
        "status": "状态", "reason": "原因", "units": "研究份额", "price": "成交价",
        "notional": "成交金额", "commission": "佣金及卖出费", "slippage_cost": "滑点成本",
    }), hide_index=True, width="stretch")
with coverage:
    st.subheader("市场指数来源")
    for key, reference in references.items():
        st.json({
            "指数": INDEX_LABELS[key], "代码": reference["symbol"], "状态": reference["status"],
            "来源": reference.get("provenance"), "日期覆盖": reference.get("coverage"),
            "区间数据指纹": reference.get("input_fingerprint"),
        }, expanded=False)
    st.caption("指数按组合首个估值日的收盘点位归一为 1；双方观察相同日期，首日收益为 0。任一交易日不匹配时不计算该指数的收益差。")
    st.dataframe(result["cache_coverage"].rename(columns={
        "code": "代码", "name": "名称", "adjust": "复权", "rows": "行数",
        "first_date": "首日", "last_date": "末日",
    }), hide_index=True, width="stretch")
    st.warning(
        "缺少历史成分、财务时点数据、行业和市值、退市处置及准确涨跌停状态。"
        "日线成交量和一字 K 线仅用于近似成交约束，没有容量或部分成交模型。"
        "未成交订单当天作废，下一次调仓再计算。费用为固定情景参数，不是历史费率表。"
    )
    st.caption("同池等权使用同一信号日的有效候选集合、相同调仓日期、现金下限、权重上限与费用。现金不计息。")
    st.caption("RankIC 和分组结果会排除没有可用未来开盘价的标签；末期及缺数样本可能不足。股票简称仅用于展示。")
    st.dataframe(result["factor_coverage"].rename(columns={
        "date": "日期", "sum": "有效因子股票数", "count": "固定股票池数",
    }), hide_index=True, width="stretch")
    st.json({"因子参数": meta["factors"], "组合参数": meta["portfolio"], "数据指纹": meta["fingerprint"]})
