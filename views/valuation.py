"""Estimate five-price thresholds and screen index constituents or entire markets."""

from datetime import datetime
from functools import partial
from time import monotonic
from zipfile import BadZipFile

import pandas as pd
import requests
import streamlit as st
from xlrd.biffh import XLRDError

from core.stock_quotes import CHINA_TZ
from core.stock_valuation import PERPETUAL_GROWTH, SCENARIOS
from core.valuation_audit import parameter_values, percent
from core.valuation_comparison import screen_labels, relative_gap
from core.valuation_estimates import Estimate, PARAMETERS, PARAMETER_NAMES
from core.valuation_forecast import FiscalEvidence
from core.valuation_history import fetch_periods
from core.valuation_market import (
    SCOPES, MARKETS, QUOTE_REFRESH_SECONDS, fetch_board, fetch_catalog, fetch_fx, fetch_quotes, fetch_reports, quote_session,
)
from core.valuation_report import build_report, report_csv, report_html, reports_zip
from core.valuation_screen import (
    IndependentConfig, ScreenConfig, estimate_risk_group, estimate_universe, filter_matches, screen_universe,
)
from core.valuation_snapshot import save_snapshot
from views.valuation_detail import render_estimate, render_screen_detail
from views.valuation_manual import render_manual


DATA_ERRORS = (ValueError, TypeError, KeyError, OSError, requests.RequestException, BadZipFile, XLRDError)
DEFAULT_SCOPE = "sh"
SCAN_MODEL = 8
DISPLAY_COLUMNS = {
    "code": "代码", "name": "名称", "market": "市场", "price": "行情价", "currency": "币种",
    "data_status": "财务资格", "quality_reason": "拦截依据", "effective_passed": "财务准入且常规通过",
    "critical_share_gap": "关键股数最大偏差（小数）", "funding_check": "基准及保守现金",
    "initial_pe": "保守起点 PE", "exit_pe": "保守退出 PE", "pe_change": "PE 变化（小数）",
    "pe_dependency": "盈利下降且 PE 扩张超 50%", "no_expansion_irr": "不扩张 IRR（小数）",
    "no_expansion_pass": "不扩张达底线", "earnings_contribution": "盈利贡献（小数）",
    "pe_contribution": "倍数贡献（小数）", "dividend_contribution": "股息贡献（小数）",
    "cost_stability": "资本成本稳定性", "cost_range": "窗口 k 范围",
    "status": "综合筛选状态", "regular_passed": "常规通过",
    "threshold": "初筛门槛", "gap": "初筛差距 (%)", "base": "初筛基准", "repair": "初筛修复",
    "stress": "初筛压力", "joint_stress": "联合压力价", "joint_total": "联合压力累计损益 (%)",
    "higher_k_threshold": "k +0.5 个百分点门槛", "alternate_threshold": "较低起点门槛",
    "quote_time": "报价时间", "flags": "预警", "start_eps": "报价币起点 EPS", "start_basis": "起点口径",
    "eps_end": "盈利截止",
    "overrides": "人工覆盖", **{f"param_{key}": f"{name} (%)" for key, name in PARAMETER_NAMES.items()},
}


def _load_quotes(market, universe, warnings, previous=None):
    label = MARKETS[market]
    quotes, failed_batches = fetch_quotes(market, universe.members)
    if failed_batches:
        warnings.append(f"{label}有 {failed_batches} 批行情请求失败，结果覆盖不完整。")
    if not quotes:
        warnings.append(f"{label}没有符合时效的有效行情。")
    elif previous:
        # Keep the trading date used to select financial history and weekly returns.
        session = quote_session(previous)
        if quote_session(quotes) != session:
            warnings.append(f"{label}刷新行情时交易日发生变化，已跳过该市场，请重新筛选。")
            return {}
        older = {code for code, quote in quotes.items() if code in previous and quote.time < previous[code].time}
        if older:
            warnings.append(f"{label}刷新后有 {len(older)} 只股票的报价时间倒退，已跳过。")
            quotes = {code: q for code, q in quotes.items() if code not in older and q.time.date() == session}
    return quotes


def _archive(snapshot, *, manual=False):
    snapshot.pop("archive", None)
    snapshot.pop("archive_error", None)
    if (manual or snapshot.get("auto_save")) and snapshot["inputs"]:
        try:
            snapshot["archive"] = save_snapshot(snapshot).name
        except (OSError, TypeError, ValueError, KeyError) as exc:
            snapshot["archive_error"] = f"本次结果未保存到本地：{exc}"


def _calculate(snapshot):
    stats, rows, skipped = [], [], []
    for market, (universe, quotes, reports, estimates) in snapshot["inputs"].items():
        candidates, rejected, session = screen_universe(
            market, universe, quotes, reports, snapshot["fx"], snapshot["settings"], estimates, snapshot["individual"],
        )
        rows.append(candidates)
        skipped.append(rejected)
        stats.append({
            "市场": MARKETS[market], "名单来源": universe.source,
            "名单日期": universe.as_of.isoformat() if universe.as_of else None,
            "名单股数": len(universe.members), "有效报价": sum(quote.time.date() == session for quote in quotes.values()),
            "参与估值": len(candidates), "跳过": len(rejected), "报价交易日": session.isoformat() if session else None,
        })
    snapshot.update(
        stocks=pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(),
        skipped=pd.concat(skipped, ignore_index=True) if skipped else pd.DataFrame(), stats=pd.DataFrame(stats),
    )


def _scan(scope, markets, settings, auto_save=False):
    today = datetime.now(CHINA_TZ).date()
    inputs, quote_starts, warnings = {}, {}, []
    risk_failures = {}
    fx = {}
    progress = st.progress(0, text="加载股票名单")
    try:
        for i, market in enumerate(markets):
            label = MARKETS[market]
            progress.progress(i / len(markets), text=f"加载{label}股票名单")
            try:
                universe = fetch_catalog(market) if scope == "all" else fetch_board(scope)
            except requests.Timeout:
                warnings.append(f"{label}名单下载超时，重试后仍未取得有效名单，请稍后重新筛选。")
                continue
            except DATA_ERRORS as exc:
                warnings.append(f"{label}名单不可用：{exc}")
                continue
            progress.progress((i + 0.05) / len(markets), text=f"{label} · {len(universe.members)} 只 · 获取年报每股收益")
            codes = tuple(sorted(member.report_code for member in universe.members)) if scope != "all" else None
            try:
                reports = fetch_reports(market, today, codes)
            except DATA_ERRORS as exc:
                reports = {}
                warnings.append(f"{label}财报获取失败：{exc}")
            if not reports:
                warnings.append(f"{label}没有可用年报 EPS。")
            progress.progress((i + 0.1) / len(markets), text=f"{label} · 获取行情")
            quote_starts[market] = monotonic()
            quotes = _load_quotes(market, universe, warnings)
            estimates = {}
            if isinstance(settings, IndependentConfig) and quotes and reports:
                def report_progress(fraction, text):
                    progress.progress((i + 0.15 + 0.84 * fraction) / len(markets), text=f"{label} · {text}")

                estimates, issues = estimate_universe(
                    market, universe, quotes, reports, settings, fetch_periods, report_progress,
                    risk_failures=risk_failures,
                )
                warnings.extend(issues)
            inputs[market] = universe, quotes, reports, estimates
        if "HK" in inputs:
            try:
                fx = fetch_fx()
            except DATA_ERRORS as exc:
                warnings.append(f"汇率获取失败，无法换算的港股会跳过：{exc}")
        for market, (universe, quotes, reports, estimates) in inputs.items():
            if quotes and reports and monotonic() - quote_starts[market] >= QUOTE_REFRESH_SECONDS:
                progress.progress(0.99, text=f"{MARKETS[market]} · 刷新行情")
                latest = _load_quotes(market, universe, warnings, quotes)
                inputs[market] = universe, latest, reports, estimates
    finally:
        progress.empty()
    snapshot = {
        "auto_save": auto_save, "scope": scope, "markets": tuple(markets), "settings": settings, "inputs": inputs, "model": SCAN_MODEL,
        "individual": {}, "fx": fx, "warnings": warnings, "risk_failures": risk_failures,
        "time": datetime.now(CHINA_TZ).isoformat(timespec="seconds"),
    }
    _calculate(snapshot)
    _archive(snapshot)
    return snapshot


def _retry_risk(saved, market, currency):
    universe, quotes, reports, estimates = saved["inputs"][market]
    symbols, _ = saved["risk_failures"][market, currency]
    updated = estimates.copy()
    progress = st.progress(0, text="重试风险数据")
    try:
        reason = estimate_risk_group(
            market, currency, quote_session(quotes), symbols, updated,
            lambda fraction, text: progress.progress(fraction, text=text),
        )
    finally:
        progress.empty()
    failures = saved["risk_failures"].copy()
    if reason:
        failures[market, currency] = symbols, reason
    else:
        del failures[market, currency]
    inputs = {**saved["inputs"], market: (universe, quotes, reports, updated)}
    snapshot = {**saved, "inputs": inputs, "risk_failures": failures}
    if not reason:
        snapshot["risk_updated"] = datetime.now(CHINA_TZ).isoformat(timespec="seconds")
    _calculate(snapshot)
    _archive(snapshot)
    st.session_state["valuation_scan"] = snapshot
    st.rerun()


def _parameter_fields(defaults, prefix, *, estimates=None):
    fields = {}
    reference = parameter_values(ScreenConfig())
    for group in (SCENARIOS, PARAMETERS[4:]):
        for col, key in zip(st.columns(len(group)), group):
            minimum = -90.0 if key in SCENARIOS else 0.0 if key == "payout" else 1.01
            widget_key = f"{prefix}_{key}"
            if widget_key not in st.session_state and key in defaults:
                st.session_state[widget_key] = defaults[key] * 100
            value = col.number_input(
                PARAMETER_NAMES[key] + " (%)", min_value=minimum, max_value=100.0,
                value=None, step=0.1, format="%.2f", key=widget_key,
                placeholder="沿用本次筛选" if estimates is not None else "逐股自动估算",
            )
            if estimates is not None:
                fallback = {"repair": "不适用", "new_return": "随最终 k"}.get(key, "待核验")
                col.caption("系统估算：" + (percent(estimates[key]) if key in estimates else fallback))
            else:
                col.caption(f"统一参数默认值：{percent(reference[key])}")
            if value is not None:
                fields[key] = value / 100
    return fields


def _clear_fields(prefix):
    for key in PARAMETERS:
        st.session_state[f"{prefix}_{key}"] = None


def _update_stock(prefix, market, code, restore=False):
    saved = st.session_state["valuation_scan"]
    if restore:
        _clear_fields(prefix)
    changes = {key: st.session_state[f"{prefix}_{key}"] / 100 for key in PARAMETERS
               if st.session_state[f"{prefix}_{key}"] is not None}
    if changes:
        saved["individual"][market, code] = changes
    else:
        saved["individual"].pop((market, code), None)
    _calculate(saved)
    saved.pop("archive", None)



def _screen_controls(saved):
    choices = list(SCOPES)
    prior = st.session_state.get("valuation_last_scope", DEFAULT_SCOPE)
    if prior not in SCOPES:
        prior = DEFAULT_SCOPE
        st.session_state.pop("valuation_scope", None)
    scope = st.selectbox(
        "筛选范围", choices, index=choices.index(prior), key="valuation_scope",
        format_func=SCOPES.get,
    )
    st.session_state["valuation_last_scope"] = scope
    markets = ["A"]
    if scope == "all":
        markets = st.multiselect(
            "全市场范围", list(MARKETS), default=st.session_state.get("valuation_last_markets", list(MARKETS)),
            format_func=MARKETS.get, key="valuation_markets",
        )
        st.session_state["valuation_last_markets"] = markets
    default = saved["settings"] if saved and saved["scope"] == scope else IndependentConfig()
    style = st.radio("参数模式", ["逐股估值", "统一参数"], index=int(isinstance(default, ScreenConfig)),
                     horizontal=True, key="valuation_parameter_mode")
    independent = style == "逐股估值"
    with st.form("valuation_screen_params"):
        cols = st.columns(4)
        years = cols[0].number_input("持有年数", min_value=1, max_value=20, value=default.years)
        target = cols[1].number_input("目标年化 (%)", min_value=-50.0, max_value=100.0, value=default.target * 100)
        floor = cols[2].number_input("保守底线 (%)", min_value=-50.0, max_value=100.0, value=default.floor * 100)
        cols[3].metric("常规永续增长", f"{PERPETUAL_GROWTH:.0%}")
        if independent:
            prior_cap = getattr(default, "dividend_growth_cap", 0.01)
            cap_enabled = st.checkbox("限制每股股息增长（含人工派息率）", value=prior_cap is not None)
            dividend_cap = st.number_input(
                "自动派息 · 每股股息年增上限 (%)", 0.0, 100.0,
                (prior_cap if prior_cap is not None else .01) * 100, step=0.5,
                help="独立于永续增长率；取消勾选或缺历史每股股息时不启用，仍受现金和扩张需求约束。",
            )
            with st.expander("批量人工覆盖（可选）"):
                rates = _parameter_fields(getattr(default, "overrides", {}), "valuation_auto")
        else:
            config = default if isinstance(default, ScreenConfig) else ScreenConfig()
            with st.expander("统一情景假设", expanded=True):
                rates = _parameter_fields(parameter_values(config), "valuation_uniform")
        auto_save = st.checkbox("自动保存本次全名单预测快照", value=True, key="valuation_archive_enabled",
                                help="保存在运行程序的电脑 data/valuation_snapshots，含跳过项、财报、风险样本和人工输入。")
        submitted = st.form_submit_button("开始筛选", type="primary", icon=":material/search:")
        if independent and rates:
            st.form_submit_button("清空批量覆盖", icon=":material/restart_alt:",
                                  on_click=_clear_fields, args=("valuation_auto",))
    if submitted:
        st.session_state.pop("valuation_scan", None)
        if not markets:
            st.warning("至少选择一个市场。")
        else:
            try:
                if independent:
                    settings = IndependentConfig(years, target / 100, floor / 100, rates, dividend_cap / 100 if cap_enabled else None)
                elif len(rates) == len(PARAMETERS):
                    settings = ScreenConfig(years, target / 100, floor / 100, tuple(rates[k] for k in SCENARIOS),
                                            rates["payout"], rates["cost"], rates["new_return"])
                else:
                    raise ValueError("统一参数模式须填写全部假设")
                st.session_state["valuation_scan"] = _scan(scope, markets, settings, auto_save)
            except DATA_ERRORS as exc:
                st.error(f"筛选未完成：{exc}")
    return scope, tuple(markets), independent


def _open_detail(market, code):
    st.query_params["stock"] = f"{market}:{code}"
    st.rerun()


def _review_pending(saved, query):
    skipped = saved["skipped"]
    if skipped.empty:
        return
    pending = skipped[skipped["详情"].ne("")]
    if query:
        pending = pending[pending["代码"].str.contains(query, case=False, regex=False)
                          | pending["名称"].str.contains(query, case=False, regex=False)]
    if not pending.empty:
        with st.expander(f"参数待核验 · {len(pending)} 只"):
            pending = pending.reset_index(drop=True)
            stamp = saved.get("risk_updated", saved["time"])
            grid = st.dataframe(pending, hide_index=True, width="stretch", on_select="rerun",
                                selection_mode="single-row", key=f"pending_{stamp}_{query}")
            selected = grid.selection.rows
            if st.button("核对并补充参数", disabled=not selected, icon=":material/edit_note:") and selected:
                row = pending.iloc[selected[0]]
                _open_detail(row["市场"], row["代码"])


def _results(saved):
    if saved["inputs"] and not saved.get("archive") and st.button("另存当前全名单快照"):
        _archive(saved, manual=True)
    if saved.get("archive_error"):
        st.warning(saved["archive_error"])
    if saved.get("archive"):
        st.caption(f"全名单快照：data/valuation_snapshots/{saved['archive']}")
    for warning in saved["warnings"]:
        st.warning(warning)
    for (market, currency), (symbols, reason) in saved.get("risk_failures", {}).items():
        label = f"{MARKETS[market]} · {currency}"
        st.warning(f"{label}：{reason}。{len(symbols)} 只股票暂时无法自动计算股权资本成本 k。")
        if saved["inputs"][market][1] and st.button(
            f"重试风险数据 · {label}", key=f"retry_risk_{market}_{currency}", icon=":material/refresh:",
            help="只补取该组的风险数据和个股周线，沿用本次报价、财报和人工覆盖。",
        ):
            _retry_risk(saved, market, currency)
    if saved["stats"].empty:
        return
    settings = saved["settings"]
    independent = isinstance(settings, IndependentConfig)
    basis = "逐股估值 · 财年起点与逐年资金约束 · EPS 年增列为复合增速" if independent else "年报 EPS · 统一情景假设"
    st.caption(f"采集完成：{saved['time']} · {basis} · 行情可能延迟 · 条件初筛，非正式 B 五价")
    if "risk_updated" in saved:
        st.caption(f"风险数据补取：{saved['risk_updated']} · 行情和财报仍为原快照")
    if independent and (settings.overrides or saved["individual"]):
        names = "、".join(PARAMETER_NAMES[key] for key in settings.overrides)
        st.caption(f"批量覆盖：{names or '无'} · 个股覆盖：{len(saved['individual'])} 只")
    basis_col, a, b, c = st.columns([1.25, 1.65, 1, 1])
    labels = screen_labels(independent)
    options = list(labels)
    prior_benchmark = saved.get("benchmark", "threshold")
    benchmark = basis_col.selectbox(
        "筛选依据", options, format_func=labels.get, key="valuation_benchmark",
        index=options.index(prior_benchmark) if prior_benchmark in labels else 0,
        help="统一目标让保守与基准都按目标收益折现；多窗口要求完整、104、52 周三个不同有效窗口，取最低门槛。双零指永续增长和持有期分红贡献均为零。零增长分别按已实现或预测盈利起点。"
             "λ 为稳定期现金转化率的测试值。",
    )
    saved["benchmark"] = benchmark
    tolerance, previous_direction, previous_query = st.session_state.get("valuation_last_filter", (5.0, "接近门槛", ""))
    directions = ["接近门槛", "不高于门槛", "全部已估值"]
    direction = a.radio("价格范围", directions, horizontal=True,
                        index=directions.index(previous_direction), key="valuation_filter_direction")
    tolerance = b.number_input("距门槛 ± (%)", min_value=0.0, max_value=100.0, value=tolerance,
                               disabled=direction != "接近门槛", key="valuation_filter_tolerance")
    query = c.text_input("代码或名称", value=previous_query, key="valuation_filter_query").strip()
    st.session_state["valuation_last_filter"] = tolerance, direction, query
    pool = saved["stocks"]
    review = False
    if independent and not pool.empty:
        blocked = ~pool["data_eligible"]
        if blocked.any():
            review = st.checkbox(f"仅查看财务口径待核验 · {blocked.sum()} 只（原始试算，不受价格范围限制）",
                                 key="valuation_quality_review")
            pool = pool.loc[blocked if review else ~blocked]
    matches = pool if review or direction == "全部已估值" else filter_matches(
        pool, tolerance / 100, direction == "不高于门槛", benchmark=benchmark)
    with st.expander("附加稳健性筛选（默认不限）"):
        require_target = st.checkbox("仅保留统一目标收益通过")
        require_margin = independent and st.checkbox("仅保留保守利润率不高于基准时仍通过")
        require_windows = independent and st.checkbox("仅保留多窗口资本成本通过（排除资料不足）")
        require_stable = independent and st.checkbox("仅保留窗口 k 极差不超过 2 个百分点")
        no_expansion = st.checkbox("要求保守退出 PE 不扩张仍达底线")
        avoid_expansion = st.checkbox("排除保守盈利下降且 PE 扩张超过 50%")
        require_k8 = st.checkbox("要求固定 k=8% 双门槛通过")
        require_cash = independent and st.checkbox("仅保留基准及保守预测均未见累计现金缺口（排除资料不足）")
        if not matches.empty and not review:
            if no_expansion:
                matches = matches[matches["no_expansion_pass"]]
            if avoid_expansion:
                matches = matches[~matches["pe_dependency"]]
            if require_k8:
                matches = matches[matches["price"] <= matches["fixed_k_8"]]
            if require_cash:
                matches = matches[matches["funding_check"] == "预测未见缺口"]
            if require_target:
                matches = matches[matches["price"] <= matches["uniform_target"]]
            if require_margin:
                matches = matches[matches["price"] <= matches["margin_cap"]]
            if require_windows:
                matches = matches[matches["price"] <= matches["robust"]]
            if require_stable:
                matches = matches[matches["cost_stability"].isin(("较稳定", "一般"))]
    if query and not matches.empty:
        matches = matches[matches["code"].str.contains(query, case=False, regex=False)
                          | matches["name"].str.contains(query, case=False, regex=False)].reset_index(drop=True)
    cols = st.columns(3)
    cols[0].metric("名单股票", int(saved["stats"]["名单股数"].sum()))
    cols[1].metric("参与估值", len(saved["stocks"]))
    cols[2].metric("当前结果", len(matches))
    if matches.empty:
        if saved["stocks"].empty:
            st.warning("没有股票具备本次计算所需的数据。")
        else:
            st.info("没有股票符合当前价格范围及附加条件。")
    else:
        columns = {**DISPLAY_COLUMNS, **{k: label for k, label in labels.items() if k != "threshold"}}
        export = matches[list(columns)].rename(columns=columns).copy()
        for column in ("初筛差距 (%)", "联合压力累计损益 (%)", *(columns[f"param_{k}"] for k in PARAMETERS)):
            export[column] = pd.to_numeric(export[column]) * 100
        export["筛选依据"] = labels[benchmark]
        gap = relative_gap(matches, benchmark)
        export["当前依据结果"] = gap.map(lambda x: "资料不足" if pd.isna(x) else "通过" if x <= 0 else "未通过")
        if review:
            export["当前依据结果"] = "待核验，仅试算"
            st.warning("原始输入存在冲突，以下价格和预测不具备有效筛选资格；仅按代码或名称过滤。")
        visible = ["代码", "名称", "市场", "行情价", "币种", "综合筛选状态", "当前依据结果"]
        if benchmark != "threshold":
            export["筛选差距 (%)"] = gap * 100
            visible.extend([labels[benchmark], "筛选差距 (%)"])
        visible.extend(["初筛门槛", "初筛差距 (%)", "k +0.5 个百分点门槛", "初筛基准", "初筛修复", "初筛压力"])
        if independent:
            visible.extend(["财务资格", "基准及保守现金", "不扩张达底线", labels["margin_cap"], labels["margin_robust_target"], "资本成本稳定性", "窗口 k 范围", labels["robust"], labels["robust_target"]])
            visible.extend(["较低起点门槛", "联合压力累计损益 (%)"])
        visible.extend(["预警", "报价时间"])
        visible.insert(7, labels["uniform_target"])
        table = export[list(dict.fromkeys(visible))].copy()
        if independent:
            table["初筛修复"] = table["初筛修复"].map(lambda v: "不适用" if pd.isna(v) else f"{v:.4f}")
            export["初筛修复"] = export["初筛修复"].astype(object).fillna("不适用")
        table["市场"] = table["市场"].map(MARKETS)
        stamp = saved.get("risk_updated", saved["time"])
        selection = st.dataframe(
            table, hide_index=True, width="stretch", height=min(430, 38 + len(table) * 35),
            key=(f"valuation_candidates_{stamp}_{benchmark}_{tolerance}_{direction}_{query}"
                 f"_{review}_{no_expansion}_{avoid_expansion}_{require_k8}_{require_cash}_{require_target}_{require_margin}_{require_windows}_{require_stable}"),
            on_select="rerun", selection_mode="single-row",
            column_config={
                name: st.column_config.NumberColumn(format=format_) for name, format_ in {
                    "行情价": "%.4f", "初筛差距 (%)": "%+.2f%%", "初筛基准": "%.4f",
                    "初筛门槛": "%.4f", "k +0.5 个百分点门槛": "%.4f", "较低起点门槛": "%.4f",
                    **({labels[benchmark]: "%.4f"} if benchmark != "threshold" else {}),
                    **({"筛选差距 (%)": "%+.2f%%"} if benchmark != "threshold" else {}),
                    "初筛压力": "%.4f", "联合压力累计损益 (%)": "%+.2f%%",
                }.items() if name in table
            },
        )
        actions = st.columns(3)
        selected = selection.selection.rows
        if actions[0].button("查看测算明细", disabled=not selected, type="primary", icon=":material/open_in_new:") and selected:
            stock = matches.iloc[selected[0]]
            _open_detail(stock["market"], stock["code"])
        actions[1].download_button(
            "下载待核验 CSV" if review else "下载候选 CSV", export.to_csv(index=False).encode("utf-8-sig"), file_name="valuation_screen.csv",
            mime="text/csv", icon=":material/download:",
        )
        # The download runs later, so preserve the overrides that produced these exact rows.
        snapshot = {**saved, "individual": saved["individual"].copy()}
        actions[2].download_button(
            f"全量导出明细 ZIP（{len(matches)} 只）", data=partial(reports_zip, snapshot, matches),
            file_name=f"valuation_{saved['scope']}_{len(matches)}.zip", mime="application/zip",
            icon=":material/folder_zip:", on_click="ignore",
        )
    if independent:
        _review_pending(saved, query)
    with st.expander("数据覆盖与跳过原因"):
        st.dataframe(saved["stats"], hide_index=True, width="stretch")
        skipped = saved["skipped"]
        if not skipped.empty:
            st.dataframe(skipped.groupby(["市场", "原因"]).size().reset_index(name="数量"), hide_index=True, width="stretch")
            st.dataframe(skipped, hide_index=True, width="stretch")
            st.download_button(
                "下载跳过明细", data=skipped.to_csv(index=False).encode("utf-8-sig"), file_name="valuation_skipped.csv",
                mime="text/csv", icon=":material/download:",
            )


def _verify_shares(saved, market, member, inputs, prefix):
    with st.expander("核实历史加权股数 · 本次快照"):
        st.caption("财报当期累计加权股数，单位为股，统一到报价日送转拆并口径。留空沿用自动股数。")
        rows = pd.DataFrame([{"截止日": p.end, "自动股数": p.capital_shares or p.implied_shares,
                              "同口径反推股数": p.implied_shares, "来源或估算口径": p.share_basis,
                              "核实加权股数": p.verified_shares, "来源及页码": p.share_source}
                             for p in reversed(inputs.periods)])
        rows["核实加权股数"] = rows["核实加权股数"].astype(float)
        with st.form(prefix + "_shares"):
            edited = st.data_editor(
                rows, hide_index=True, width="stretch",
                disabled=["截止日", "自动股数", "同口径反推股数", "来源或估算口径"],
                column_config={"核实加权股数": st.column_config.NumberColumn(min_value=1, format="%.2f")},
                key=prefix + "_share_rows",
            )
            if not st.form_submit_button("更新股本并重算", icon=":material/calculate:"):
                return
        corrections = {r["截止日"]: (r["核实加权股数"], r["来源及页码"] or "") for r in edited.to_dict("records")
                       if pd.notna(r["核实加权股数"])}
        pool, quotes, reports, estimates = saved["inputs"][market]
        code = member.report_code
        try:
            revised = inputs.verify_shares(corrections, reports[code].end, quote_session(quotes))
        except ValueError as exc:
            st.error(str(exc))
            return
        updated = (pool, quotes, reports, {**estimates, code: revised})
        saved["inputs"] = {**saved["inputs"], market: updated}
        _calculate(saved)
        saved.pop("archive", None)
    
        st.rerun()


def _verify_fiscal_start(saved, market, member, inputs, prefix):
    outlook = inputs.drivers.outlook
    if not outlook.partial:
        return
    evidence = outlook.evidence
    with st.expander("未披露期间经营预测 · 本次快照"):
        with st.form(prefix + "_fiscal"):
            left, right = st.columns(2)
            sales = left.number_input("剩余期间营收（财报币元）", min_value=0.0,
                                      value=float(evidence.revenue) if evidence else None, format="%.2f")
            profit = right.number_input("剩余期间估值利润（财报币元）",
                                        value=float(evidence.profit) if evidence else None, format="%.2f")
            source = st.text_input("订单、交付或财报指引依据", value=evidence.source if evidence else "")
            apply = st.form_submit_button("采用预测并重算", icon=":material/calculate:")
            clear = st.form_submit_button("恢复自动补全", disabled=evidence is None, icon=":material/restart_alt:")
        if not apply and not clear:
            return
        pool, quotes, reports, estimates = saved["inputs"][market]
        code = member.report_code
        try:
            revised = inputs.verify_start(None if clear else FiscalEvidence(sales, profit, source),
                                          reports[code].end, quote_session(quotes))
        except ValueError as exc:
            st.error(str(exc))
            return
        saved["inputs"] = {**saved["inputs"], market: (pool, quotes, reports, {**estimates, code: revised})}
        _calculate(saved)
        saved.pop("archive", None)
    
        st.rerun()


def _detail(audit_id, saved):
    back, html, csv = st.columns(3)
    if back.button("返回筛选结果", icon=":material/arrow_back:"):
        del st.query_params["stock"]
        st.rerun()
    market, sep, code = audit_id.partition(":")
    if not sep or not saved or market not in saved["inputs"]:
        st.warning("当前会话没有这条扫描快照。")
        return
    stocks = saved["stocks"]
    selected = stocks.loc[stocks["market"].eq(market) & stocks["code"].eq(code)] if not stocks.empty else stocks
    universe, _, reports, estimates = saved["inputs"][market]
    member = next((m for m in universe.members if m.code == code), None)
    inputs = estimates.get(member.report_code) if member else None
    settings = saved["settings"]
    if selected.empty and not isinstance(inputs, Estimate):
        st.warning("该股票不在本次扫描快照中。")
        return
    stock = selected.iloc[0].to_dict() if not selected.empty else {
        "market": market, "code": code, "name": member.name, "report_code": member.report_code,
    }
    report = build_report(saved, stock)
    html.download_button(
        "导出待核验报告 HTML" if selected.empty else "导出完整明细报告 HTML",
        data=report_html(report), file_name=report.filename + ".html", mime="text/html",
        icon=":material/description:", on_click="ignore",
    )
    csv.download_button(
        "下载明细数据 CSV", data=report_csv(report), file_name=report.filename + ".csv", mime="text/csv",
        icon=":material/download:", on_click="ignore",
    )
    if isinstance(inputs, Estimate):
        if inputs.blockers:
            st.error("财务口径待核验，仅保留原始试算。" + "；".join(inputs.blockers))
        st.title(f"{member.name} · {code}")
        custom = saved["individual"].get((market, code), {})
        missing = inputs.missing({**settings.overrides, **custom})
        if missing:
            st.warning("待核验：" + "、".join(PARAMETER_NAMES[k] for k in missing))
        st.caption(f"{MARKETS[market]} · {universe.source} · {saved['time']} · 逐股历史估算，非正式 B 五价")
        render_estimate(inputs, settings.overrides, custom, market, reports[member.report_code].currency)
        with st.expander("仅覆盖这只股票 · 本次快照", expanded=bool(missing or custom)):
            prefix = f"valuation_single_{saved['time']}_{market}_{code}"
            with st.form(prefix):
                _parameter_fields(custom, prefix, estimates=inputs.values)
                st.form_submit_button("更新本股估值", icon=":material/calculate:",
                                      on_click=_update_stock, args=(prefix, market, code))
                st.form_submit_button("恢复筛选参数", icon=":material/restart_alt:",
                                      on_click=_update_stock, args=(prefix, market, code, True))
        _verify_shares(saved, market, member, inputs, prefix)
        _verify_fiscal_start(saved, market, member, inputs, prefix)
        if selected.empty:
            if not missing:
                st.warning("本股缺少有效行情、财报或汇率，无法计价。")
            return
        settings = settings.resolve(inputs, custom)
    render_screen_detail(stock, settings, universe.source,
                         universe.as_of.isoformat() if universe.as_of else None, inputs=inputs,
                         benchmark=saved.get("benchmark", "threshold"))


saved = st.session_state.get("valuation_scan")
if saved and saved.get("model") != SCAN_MODEL:
    saved = None
    st.session_state.pop("valuation_scan", None)
audit_id = st.query_params.get("stock")
if audit_id:
    _detail(audit_id, saved)
else:
    st.title("估值筛选")
    mode = st.radio("估值视图", ["批量筛选", "个股五价"], horizontal=True, label_visibility="collapsed")
    if mode == "个股五价":
        render_manual()
    else:
        scope, markets, independent = _screen_controls(saved)
        saved = st.session_state.get("valuation_scan")
        if (saved and saved["scope"] == scope and saved["markets"] == markets
                and independent == isinstance(saved["settings"], IndependentConfig)):
            _results(saved)
