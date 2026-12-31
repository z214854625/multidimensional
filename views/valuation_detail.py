"""Audit tables shared by the scan detail and the individual valuation workspace."""

from dataclasses import asdict

import pandas as pd
import streamlit as st

from core.stock_valuation import present_value, wait_one_year
from core.valuation_audit import (
    SCENARIO_LABELS, SCREEN_LABELS, Rate, amount, annual_rows, audit_rows, comparison_sections, display, estimate_sections,
    exit_rows, input_section, operating_section, percent, price_section, repair_section, reverse_rows,
    screening_section, sensitivity_sections,
)
from core.valuation_comparison import screen_labels, relative_gap
from core.valuation_market import MARKETS
from core.valuation_review import RATE_TOLERANCE, ReviewEvidence, stability_checks
from core.valuation_screen import projected_paths
from views.valuation_inputs import BRIDGE, CAPITAL, POST_EXIT


PRICE_LABELS = {
    "base": "基准价", "repair": "提前参与价", "dual": "双门槛上限", "stress": "压力情景价", "combined": "综合价",
}
TRIAL_LABELS = {
    "base": "基准试算", "repair": "持续修复试算", "dual": "双门槛试算", "stress": "压力试算", "combined": "加权试算",
}


def _table(rows):
    # Mixed audit and price columns contain both amounts and status text.
    formatted = [{k: display(v) if isinstance(v, Rate) or k == "数值" or "输出" in row else v
                  for k, v in row.items()} for row in rows]
    st.dataframe(pd.DataFrame(formatted), hide_index=True, width="stretch", placeholder=display(None))


def _section(section):
    for rows in section.tables:
        _table(rows)
    for note in section.notes:
        st.caption(note)
    if section.links:
        for col, (text, url) in zip(st.columns(len(section.links)), section.links):
            col.link_button(text, url, icon=":material/open_in_new:")


def _review_status(cash, review):
    review = review or ReviewEvidence()
    pending = review.pending()
    grouped = {}
    for name, result in cash.items():
        for issue in review.scenario_pending(result):
            grouped.setdefault(issue, []).append(SCENARIO_LABELS[name])
    pending.extend(f"{'、'.join(names)}：{issue}" for issue, names in grouped.items())
    if pending:
        st.warning("假设试算，未出正式 B 五价。待核验：\n\n" + "\n".join(f"- {issue}" for issue in pending))
    else:
        st.success("已录入人工核验依据，两期现金流与稳定期数值检查通过。")
    if review.history or review.shares or review.cash_flow or review.stability:
        with st.expander("核验依据与历史现金流"):
            for title, source in (("股本与分红", review.shares), ("资金与资产", review.cash_flow),
                                  ("稳定期", review.stability)):
                st.text(f"{title}：{source.strip() or '待核验'}")
            if review.history:
                st.dataframe(pd.DataFrame([{
                    "期间": item.period, "利润 N": item.profit, "校正盈利 E": item.budget.earnings,
                    "税差": item.budget.tax_adjustment, "利润法 F": item.budget.fcfe,
                    "经营现金流法 F": item.from_operations, "差额": item.budget.fcfe - item.from_operations,
                    "核对": "一致" if item.matched else "不符",
                } for item in review.history]), hide_index=True, width="stretch")
    return bool(pending)


def _by_year(ledger, labels):
    data = pd.DataFrame(ledger)
    data.index = [f"第 {row['year']} 年" for row in ledger]
    table = data[[name for name in labels if name in data]].rename(columns=labels).T
    st.dataframe(table.rename_axis("项目").reset_index(), hide_index=True, width="stretch",
                 column_config={name: st.column_config.NumberColumn(format="%.6f") for name in table.columns})


def _cash_ledger(cash):
    with st.expander("逐年资金对账 · 利润、分配与余额"):
        st.markdown("**利润与估值现金流 F**")
        _by_year(cash.ledger, {
            "profit": "利润 N", **BRIDGE, "earnings": "校正盈利 E", **CAPITAL,
            "borrowing": "净借款 J", "tax_adjustment": "已计税 − 现金税", "fcfe": "估值现金流 F",
        })
        st.markdown("**实收实付与派息上限**")
        _by_year(cash.ledger, {
            "fcfe": "估值现金流 F", "offset_cost": "还原估算抵消成本", "actual_adjustment": "其他还原",
            "actual_fcfe": "实际资金 F实", "opening_balance": "期初 B实", "sources": "发行等其他来源",
            "reserve_increase": "最低运营现金增量", "available": "分配前资金 U", "priority_uses": "优先承诺 A",
            "prohibited": "禁派融资及受限款", "limit": "派息上限", "planned": "计划现金股息", "paid": "公司实付 H",
            "buybacks": "实际回购总付款", "uses": "其他实付", "actual_balance": "期末 B实",
        })
        st.markdown("**估值余额与个人实收**")
        _by_year(cash.ledger, {
            "actual_balance": "期末 B实", "offset_buybacks": "抵消稀释回购", "offset_cost": "估算抵消成本",
            "valuation_adjustment": "其他估值调节", "cumulative_adjustment": "累计调节 B − B实", "balance": "期末估值余额 B",
            "diluted_adjustment": "摊薄分子调整", "numerator": "摊薄利润分子", "diluted_shares": "加权摊薄股数",
            "fx": "EPS 汇率", "eps": "报价币 EPS", "paid": "公司实付 H", "dividend_shares": "享息股数",
            "dividend_fx": "收款汇率", "quoted_dividend": "报价币计划股息/股", "gross_dividend": "税前股息/股",
            "dividend_tax": "个人税费率（小数）", "dividend": "实收股息 d",
        })
    if not cash.budgets:
        return
    with st.expander("过渡预算与跨年稳定期检验"):
        data = []
        for index, budget in enumerate(cash.budgets, 1):
            phase = "过渡" if index <= len(cash.terminal.transition) else f"Y+{index - len(cash.terminal.transition)}"
            data.append({"预测年": cash.path.years + index, "阶段": phase, **asdict(budget),
                         "F": budget.fcfe, "净再投资 I": budget.earnings - budget.fcfe,
                         "I/E": percent(budget.investment_rate)})
        st.dataframe(pd.DataFrame(data).rename(columns=POST_EXIT), hide_index=True, width="stretch")
        st.caption(f"稳定期增速和再投资率允许的绝对偏差：{RATE_TOLERANCE * 100:g} 个百分点。")
        st.dataframe(pd.DataFrame([{
            "检验": label, "预算值": percent(actual), "目标": percent(expected), "状态": "通过" if ok else "待核验",
        } for label, actual, expected, ok in stability_checks(cash)]), hide_index=True, width="stretch")


def render_calculation(paths, price, target, floor, currency, *, cash=None, terminals=None,
                       weights=None, alternative=None, review=None, key="valuation_detail", plans=None):
    pending = _review_status(cash, review) if cash else False
    if terminals:
        title, upper, labels = "批量初筛假设", "初筛上限", SCREEN_LABELS
    elif pending:
        title, upper, labels = "假设试算", "试算上限", TRIAL_LABELS
    else:
        title, upper, labels = "条件五价", "价格上限", PRICE_LABELS
    summary, returns = price_section(paths, price, target, floor, currency, title, upper, labels, weights)
    st.subheader(summary.title)
    _section(summary)
    if weights:
        st.caption(f"权重依据：{weights.source} · {weights.as_of}；全部按 {percent(target)} 折现，不加权 IRR。")
        comparison = weights.compare({name: path.value(target) for name in paths.items()})
        st.dataframe(pd.DataFrame([{
            "分组": label, **{SCENARIO_LABELS[name]: percent(w[name]) for name in paths}, upper: result,
        } for label, w, result in zip(("原权重", "替代权重"), (weights.values, weights.alternate), comparison)]),
                     hide_index=True, width="stretch")
    if (cash or terminals) and "repair" in paths:
        try:
            repair = repair_section(paths, price, target, cash, pending or bool(terminals))
        except ValueError as exc:
            st.warning(f"仅持有期修复无法计价：{exc}")
        else:
            with st.expander(repair.title, expanded=True):
                _section(repair)

    st.subheader("逐年计算")
    if st.session_state.get(key) not in paths:
        st.session_state.pop(key, None)
    scenario = st.radio("经营情景", list(paths), format_func=SCENARIO_LABELS.get, horizontal=True, key=key)
    path = paths[scenario]
    rate = floor if scenario == "conservative" and floor is not None else target
    selected = cash[scenario] if cash else None
    terminal = selected.terminal if selected else terminals[scenario] if terminals else None
    dividends_pv = present_value(path.dividends, rate)
    sale_pv = path.sale / (1 + rate) ** path.years
    cols = st.columns(3)
    cols[0].metric("股息现值", amount(dividends_pv))
    cols[1].metric("退出价现值", amount(sale_pv))
    cols[2].metric(upper, amount(path.value(rate)))
    st.caption(f"{SCENARIO_LABELS[scenario]}路径 · {percent(rate)} 年化折现 · 年末收股息，除息后卖出")
    if path.value(rate) > 0:
        st.caption(f"卖价现值占比 {percent(sale_pv / path.value(rate))}")
    annual = pd.DataFrame(annual_rows(path, rate))
    st.dataframe(annual, hide_index=True, width="stretch", column_config={
        col: st.column_config.NumberColumn(format="%.6f") for col in annual.columns if col != "预测年"
    })
    st.subheader("退出估值")
    _table(exit_rows(path, terminal, currency, rate, selected))
    if selected:
        _cash_ledger(selected)
    with st.expander("现价反推与回报"):
        _table(reverse_rows(path, price, rate, currency, returns[scenario], terminal, selected,
                            plan=plans[scenario] if plans else None))
    if alternative is not None:
        with st.expander("等待一年分界价"):
            wait = wait_one_year(path, price, rate, alternative)
            _table(audit_rows([
                ("与替代资产财富打平", wait["breakeven"], "P × (1 + 替代收益率) − 首年股息"),
                ("余下持有期达标", wait["remaining_target"], "一年后剩余股息及卖价现值"),
                ("全期目标达标", wait["whole_period_target"], "余下持有期价格 × (1 + 替代收益率) / (1 + 目标收益率)"),
            ]))
    return scenario


def render_estimate(inputs, overrides, individual, market, currency):
    sections = estimate_sections(inputs, overrides, individual, market, currency)
    parameters = next(sections)
    st.subheader(parameters.title)
    _section(parameters)
    for section in sections:
        with st.expander(section.title):
            _section(section)


def render_screen_detail(stock, settings, catalog, catalog_date, *, inputs=None, benchmark="threshold"):
    if not inputs:
        st.title(f"{stock['name']} · {stock['code']}")
        st.caption(f"{MARKETS[stock['market']]} · {catalog} · 初筛情景 · 价格单位 {stock['currency']}")
    left, middle, right = st.columns(3)
    left.metric("行情报价", amount(stock["price"]))
    middle.metric(screen_labels(inputs is not None)[benchmark], amount(stock[benchmark]))
    right.metric("报价相对筛选价", percent(relative_gap(stock, benchmark)))
    cols = st.columns(3)
    cols[0].metric("统一目标收益门槛", amount(stock["uniform_target"]))
    if inputs:
        cols[1].metric("多窗口资本成本稳健门槛", amount(stock["robust"]))
        cols[2].metric("资本成本稳定性", stock["cost_stability"])
        st.caption(f"窗口 k：{stock['cost_range']} · 资料不足时不判断稳健通过。")
    paths, terminals = projected_paths(stock["start_eps"], settings, fx=stock.get("fx"))
    checks = screening_section(stock, settings, paths, benchmark)
    st.subheader(checks.title)
    _section(checks)
    section = input_section(stock, catalog, catalog_date, inputs)
    st.subheader(section.title)
    _section(section)
    rates = [f"{SCENARIO_LABELS[key]} {percent(growth) if growth is not None else '不适用'}"
             for key, growth in zip(SCENARIO_LABELS, settings.growth)]
    st.caption(f"预测期 EPS 复合增速：{' / '.join(rates)} · 计划派息率 {percent(settings.payout)}"
               " · 不含税费 · 尚未核验项目预算，仅供初筛")
    if settings.plans:
        section = operating_section(settings, inputs, stock["report_currency"])
        with st.expander(section.title):
            _section(section)
    comparison, *tests = comparison_sections(stock, settings, paths, terminals)
    st.subheader(comparison.title)
    _section(comparison)
    for section in tests:
        with st.expander(section.title):
            _section(section)
    render_calculation(
        paths, stock["price"], settings.target, settings.floor, stock["currency"], terminals=terminals,
        key=f"valuation_scan_audit_{stock['market']}_{stock['code']}", plans=settings.plans,
    )
    for section in sensitivity_sections(stock, settings, paths, inputs):
        with st.expander(section.title, expanded=section.title.startswith("现价反推")):
            _section(section)
