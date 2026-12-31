"""Individual five-price worksheet with editable inputs for fixed PE and linked cash flow."""

from dataclasses import replace

import pandas as pd
import streamlit as st

from core.stock_valuation import (
    PERPETUAL_GROWTH, SCENARIOS, ScenarioWeights, finite, five_prices, fixed_multiple, per_share, present_value,
    required_exit, required_stable_cash,
)
from core.valuation_examples import FX, PRICE, SHARES, tencent_fixed_inputs
from views.valuation_detail import SCENARIO_LABELS, amount, percent, render_calculation
from views.valuation_inputs import (
    calculate_cash, calculate_review, cash_inputs, editor, profit_inputs, review_inputs, transition_flows,
)


def _fixed_inputs(years, scenario, use_example, key):
    if use_example and scenario == "base":
        eps, dividends, multiple = tencent_fixed_inputs()
        default = list(zip(eps, dividends))
    else:
        default, multiple = None, None
    rows = editor({"eps": "报价币 EPS", "dividend": "实收股息 / 股"}, years, default, key)
    return rows, st.number_input("退出 PE", min_value=0.0001, value=multiple, format="%.4f", key=f"{key}_pe")


def _calculate(paths_inputs, linked, origin=None):
    paths, cash = {}, {}
    for scenario, inputs in paths_inputs.items():
        rows = inputs[0]
        try:
            if linked:
                result = calculate_cash(inputs, origin)
                if result is None:
                    continue
                cash[scenario] = result
                paths[scenario] = result.path
            else:
                _, multiple = inputs
                if rows.isna().all().all() and multiple is None:
                    continue
                if rows.isna().any().any() or multiple is None:
                    raise ValueError("逐年 EPS、股息和退出 PE 没有填齐")
                paths[scenario] = fixed_multiple(rows["eps"], rows["dividend"], multiple)
        except ValueError as exc:
            raise ValueError(f"{SCENARIO_LABELS[scenario]}：{exc}") from exc
    return paths, cash


def _sensitivity(path, cash, target, floor):
    scenarios = {"原假设": path}
    if cash:
        term = cash.terminal
        for sign in (-1, 1):
            cost = term.cost + sign * 0.01
            new_return = term.return_on_new_equity + sign * 0.02
            q = min(1, max(0, cash.realization + sign * 0.1))
            fx = cash.exit_fx * (1 + sign * 0.05)
            earnings = term.earnings * (1 + sign * 0.05)
            variants = [
                (f"E = {amount(earnings)}", replace(term, earnings=earnings), cash.net_equity, cash.exit_fx),
                (f"退出 x = {amount(fx)}", term, cash.net_equity, fx),
            ]
            if q != cash.realization:
                equity = q * cash.ledger[-1]["balance"] + cash.independent_assets
                variants.append((f"q = {percent(q)}", term, equity, cash.exit_fx))
            if cost > PERPETUAL_GROWTH:
                variants.append((f"k = {percent(cost)}", replace(term, cost=cost), cash.net_equity, cash.exit_fx))
            if new_return > PERPETUAL_GROWTH:
                variants.append((f"R = {percent(new_return)}", replace(term, return_on_new_equity=new_return),
                                 cash.net_equity, cash.exit_fx))
            for label, variant, equity, exit_fx in variants:
                sale = per_share(variant.value + equity, cash.exit_shares, exit_fx)
                scenarios[label] = replace(path, sale=sale) if sale >= 0 else None
    else:
        for multiplier in (0.8, 1.2):
            scenarios[f"退出 {path.exit_pe * multiplier:.2f} 倍"] = replace(path, sale=path.sale * multiplier)
    rates = sorted({target, target + 0.02, target + 0.04} | ({floor} if floor is not None else set()))
    return pd.DataFrame([{
        "单项假设": name, "退出 PE": variant.exit_pe if variant else None,
        **{f"年化 {percent(rate)}": variant.value(rate) if variant else None for rate in rates},
    } for name, variant in scenarios.items()])


def _weight_fields(label, key):
    st.markdown(f"**{label}**")
    return {name: col.number_input(SCENARIO_LABELS[name] + " (%)", value=None, min_value=0.0, max_value=100.0,
                                   key=f"{key}_{name}") for col, name in zip(st.columns(4), SCENARIOS)}


def _fcfe_check(cash, currency, example, key):
    with st.expander("B 与 C 同口径对账 · FCFE 独立现值"):
        a, b, c = st.columns(3)
        shares = a.number_input("估值日股数", min_value=0.000001, value=SHARES if example else None,
                                format="%.6f", key=f"{key}_today_shares")
        fx = b.number_input("估值日汇率 x", min_value=0.000001, value=FX if example else None,
                            format="%.6f", key=f"{key}_today_fx")
        assets = c.number_input("估值日独立净权益（未计入 FCFE）", value=0.0 if example else None,
                                format="%.6f", key=f"{key}_today_assets")
        if any(value is None for value in (shares, fx, assets)):
            return
        try:
            values = cash.compare_fcfe(shares, fx, assets)
        except ValueError as exc:
            st.warning(str(exc))
            return
        st.caption(f"按财报币 k = {percent(cash.terminal.cost)} 折现，统一按估值日汇率换算为每股 {currency}。")
        data = []
        for label, b_key, c_key in (
            ("持有期实收股息 / 可支配 F", "receipts", "fcfe"), ("持续经营终值", "terminal", "terminal"),
            ("退出 Z / 估值日独立权益", "exit_equity", "assets_today"), ("每股合计", "b", "c"),
        ):
            data.append({"项目": label, "B 实收与卖价": values[b_key], "C 独立现值": values[c_key],
                         "差额 C − B": values[c_key] - values[b_key]})
        st.dataframe(pd.DataFrame(data), hide_index=True, width="stretch")
        st.caption("差额包括资金支配时间、个人税费、留存折价与独立资产范围。C 不再加股息或留存。")


def _reverse_only():
    years = st.number_input("持有年数", min_value=1, max_value=20, value=5, key="reverse_years")
    with st.form(f"reverse_only_{years}"):
        a, b, c = st.columns(3)
        price = a.number_input("测试买价 P", min_value=0.000001, value=None, format="%.6f")
        target = b.number_input("目标年化 (%)", min_value=-90.0, value=8.0)
        eps = c.number_input("末年 EPS（可空）", value=None, format="%.6f")
        dividends = editor({"d": "个人每股实收股息（报价币）"}, years, None, f"reverse_d_{years}")["d"]
        with st.expander("稳定年现金流要求（可选）"):
            a, b, c = st.columns(3)
            shares = a.number_input("退出对应股数", value=None, format="%.6f")
            fx = b.number_input("退出汇率 x", value=None, format="%.6f")
            equity = c.number_input("退出时另计净权益 Z", value=None, format="%.6f")
            a, b, c = st.columns(3)
            cost = a.number_input("股权资本成本 k (%)", value=None)
            earnings = b.number_input("首个稳定年盈利 E（可空）", value=None, format="%.6f")
            c.metric("永续增长", percent(PERPETUAL_GROWTH))
            transition = st.text_input("卖出后过渡 FCFE（按年，逗号分隔，空为退出即稳定）")
        submitted = st.form_submit_button("反推现价要求", type="primary", icon=":material/calculate:")
    if not submitted:
        return
    try:
        rate = finite(target, "目标年化", minimum=-100, strict=True) / 100
        result = required_exit(dividends, price, rate, eps)
        st.subheader("现价要求（非预测）")
        a, b, c = st.columns(3)
        a.metric("股息现值", amount(present_value(dividends, rate)))
        b.metric("所需除息卖价", amount(result["sale"]))
        c.metric("所需退出 PE", amount(result["pe"]))
        if any(value is None for value in (shares, fx, equity, cost)):
            st.caption("稳定年现金流待核验：退出股数、汇率、净权益或 k 未填齐。")
            return
        flows = transition_flows(transition)
        required = required_stable_cash(result["sale"], cost / 100, flows, exit_shares=shares, exit_fx=fx,
                                        net_equity=equity, earnings=earnings)
        a, b, c = st.columns(3)
        a.metric("过渡现金流卖出日现值", amount(present_value(flows, cost / 100)))
        b.metric(f"第 {years + len(flows) + 1} 年所需 FCFE", amount(required["stable_fcfe"]))
        c.metric("所需新增投资回报率 R", percent(required["new_equity_return"]))
        st.caption(required["status"])
    except ValueError as exc:
        st.error(str(exc))


def render_manual():
    source = st.radio("数据模板", ["空白", "腾讯附录（演示）"], horizontal=True)
    use_example = source != "空白"
    options = ["现金流联动", "固定退出 PE"]
    if not use_example:
        options.append("仅反推现价")
    method = st.radio("估值口径", options, horizontal=True)
    if method == "仅反推现价":
        st.session_state.pop("valuation_manual_result", None)
        _reverse_only()
        return
    linked = method == "现金流联动"
    input_key = f"valuation_manual_{int(use_example)}_{int(linked)}"
    years = st.number_input("持有年数", min_value=1, max_value=20, value=5, disabled=use_example, key=f"{input_key}_years")
    modeled = linked and not use_example and st.checkbox("按折旧前比例、税后单列损益推算 N")
    form_key = f"{input_key}_{years}_{int(modeled)}"
    if f"{form_key}_price" not in st.session_state:
        st.session_state.pop("valuation_manual_result", None)
    if use_example:
        st.caption("模板附录测试：2026-12-24 报价 359 HKD，金额与股数使用附录的等效口径；不是当前行情。")
    if linked:
        st.caption("现金流用同一财报币和数量级；x 为每单位报价币对应的财报币，同币种填 1。未核实的金额不要填 0。")
        if use_example:
            st.info("旧版假设试算：E 为 N 的 85%，股本及稳定期未核验。2032 年收入增长 3%，永续增长仍为 1%。")
    with st.form(form_key):
        cols = st.columns(3)
        price = cols[0].number_input("测试买价", min_value=0.000001, format="%.6f", value=PRICE if use_example else None,
                                     key=f"{form_key}_price")
        currency = cols[1].text_input("报价币", value="HKD" if use_example else "CNY")
        target = cols[2].number_input("目标年化 (%)", min_value=-90.0, value=8.0)
        cols = st.columns(3)
        floor = cols[0].number_input("保守底线 (%)，可留空", min_value=-90.0, value=6.0)
        alternative = cols[1].number_input("替代收益 (%)，可留空", min_value=-90.0, value=2.0)
        cols[2].metric("永续增长", percent(PERPETUAL_GROWTH))
        evidence_inputs = review_inputs(form_key, use_example) if linked else None
        origin = profit_inputs(form_key) if modeled else None
        inputs = {}
        for scenario, tab in zip(SCENARIOS, st.tabs(list(SCENARIO_LABELS.values()))):
            with tab:
                key = f"{form_key}_{scenario}"
                inputs[scenario] = (cash_inputs(years, scenario, use_example, key, modeled) if linked else
                                    _fixed_inputs(years, scenario, use_example, key))
        with st.expander("综合价权重（默认不启用）"):
            enabled = st.checkbox("启用综合价（四情景互斥且覆盖主要结果）")
            weights = _weight_fields("原权重", f"{form_key}_weights")
            alternate = _weight_fields("替代权重", f"{form_key}_alt_weights")
            evidence = st.text_input("权重依据")
            day = st.date_input("依据日期", value=None)
        submitted = st.form_submit_button("计算五价", type="primary", icon=":material/calculate:")
    if submitted:
        st.session_state.pop("valuation_manual_result", None)
        try:
            test_price = finite(price, "测试买价", minimum=0, strict=True)
            denomination = currency.strip().upper()
            if not denomination:
                raise ValueError("须填写报价币")
            goal = finite(target, "目标年化", minimum=-100, strict=True) / 100
            low = floor / 100 if floor is not None else None
            alt = alternative / 100 if alternative is not None else None
            paths, cash = _calculate(inputs, linked, origin)
            review = calculate_review(evidence_inputs) if linked else None
            w = ScenarioWeights(
                {name: finite(value, "情景权重") / 100 for name, value in weights.items()},
                evidence, day.isoformat() if day else "",
                {name: finite(value, "替代权重") / 100 for name, value in alternate.items()},
            ) if enabled else None
            five_prices(paths, goal, low, w)
            st.session_state["valuation_manual_result"] = form_key, paths, cash, test_price, denomination, goal, low, alt, w, review
        except ValueError as exc:
            st.error(str(exc))
    result = st.session_state.get("valuation_manual_result")
    if not result or result[0] != form_key:
        return
    _, paths, cash, price, currency, target, floor, alternative, weights, review = result
    st.divider()
    selected = render_calculation(
        paths, price, target, floor, currency, cash=cash or None, weights=weights, alternative=alternative,
        review=review, key=f"{form_key}_audit",
    )
    with st.expander("敏感性"):
        st.dataframe(_sensitivity(paths[selected], cash.get(selected), target, floor), hide_index=True, width="stretch")
    if cash:
        _fcfe_check(cash[selected], currency, use_example, form_key)
