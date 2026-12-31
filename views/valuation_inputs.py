"""Input tables for the linked cash-flow worksheet."""

from dataclasses import asdict

import pandas as pd
import streamlit as st

from core.stock_valuation import (
    BudgetYear, CashYear, EarningsAdjustments, Terminal, depreciation_before_profit_ratio,
    finite, linked_cash_flow, profit_after_depreciation,
)
from core.valuation_examples import tencent_cash_inputs
from core.valuation_review import HISTORY_PERIODS, HistoryCheck, ReviewEvidence


BRIDGE = {
    "recurring_cost": "补扣持续成本 (−)", "incentive_adjustment": "激励调整 (±，不含抵消成本)",
    "offset_cost": "估算抵消稀释成本 (−)", "investment_income": "剥离投资净收益 (−)",
    "investment_dividends": "保留实收投资股息 (+)", "other_adjustment": "其他调整 (±)",
}
CAPITAL = {
    "depreciation": "已扣折旧 D", "capex": "资本付款 C", "working_capital": "营运资金增量 W",
    "new_borrowing": "新增借款", "repayment": "偿还本金", "book_tax": "已计所得税",
    "cash_tax": "实付现金税", "other_cash": "其他现金调整（不含税差）",
}
SHARES = {
    "diluted_adjustment": "摊薄分子调整 (±)", "diluted_shares": "加权摊薄股数", "fx": "EPS 汇率 x",
    "dividend_shares": "享息股数", "dividend_fx": "收款汇率（空同 x）",
    "dividend_tax": "个人股息税费率 (%)", "quoted_dividend": "报价币计划股息/股（可空）",
}
FUNDS = {
    "actual_adjustment": "其他实收实付还原 (±)", "funding_sources": "发行等其他来源",
    "reserve_increase": "最低运营现金增量", "priority_uses": "优先承诺用途 A",
    "restricted_funds": "其他禁派资金", "planned_dividends": "计划实付股息 H",
    "buybacks": "实际回购总付款", "offset_buybacks": "其中抵消稀释回购",
    "funding_uses": "其他实际用途", "valuation_adjustment": "其他估值余额调节 (±)",
}
POST_EXIT = {
    "earnings": "校正盈利 E", "depreciation": "折旧 D", "capex": "资本付款 C",
    "working_capital": "营运资金增量 W", "borrowing": "净借款 J",
    "tax_adjustment": "已计税 − 现金税", "other_cash": "其他现金调整（不含税差）",
}
PROFIT_DRIVERS = {
    "revenue": "收入", "pretax_savings": "税前增量净收益", "separate_after_tax": "单列税后损益 Lₜ",
    "other_after_tax": "其他税后变化",
}


def editor(labels, years, default, key, *, dynamic=False):
    index = pd.RangeIndex(1, years + 1, name="预测年") if isinstance(years, int) else pd.Index(years, name="期间")
    frame = pd.DataFrame(default, columns=list(labels), index=index, dtype=float)
    return st.data_editor(
        frame, width="stretch", key=key, num_rows="dynamic" if dynamic else "fixed", hide_index=dynamic,
        column_config={field: st.column_config.NumberColumn(label, format="%.6f", width=max(115, 15 * len(label) + 32))
                       for field, label in labels.items()},
    )


def _number(cols, label, default, key):
    return cols.number_input(label, value=default, format="%.6f", key=key)


def profit_inputs(key):
    labels = {"profit": "正常化利润 N₀", "separate_after_tax": "单列税后损益 L₀", "depreciation": "对应折旧 D₀",
              "revenue": "起点收入", "tax": "边际税率 (%)"}
    return editor(labels, ("起点",), None, f"{key}_origin").iloc[0].to_dict()


def _profit(row, origin):
    tax = finite(origin["tax"], "边际税率", minimum=0, maximum=100) / 100
    ratio = depreciation_before_profit_ratio(
        finite(origin["profit"], "起点正常化利润"), finite(origin["depreciation"], "起点折旧", minimum=0),
        tax, origin["revenue"], finite(origin["separate_after_tax"], "单列税后损益 L₀"),
    )
    return profit_after_depreciation(row["revenue"], ratio, row["pretax_savings"], row["depreciation"],
                                     tax, row["other_after_tax"], row["separate_after_tax"])


def review_inputs(key, example):
    if example:
        return None
    with st.expander("核验资料 · 股本、历史对账与稳定期"):
        shares = st.text_input("股本、摊薄分子、分红归属与支付日期依据", key=f"{key}_equity_ref")
        cash_flow = st.text_input("现金税盾、融资、留存与存量资产去重依据", key=f"{key}_cash_ref")
        stability = st.text_input("设备更新、投产退役周期、杠杆与 k、R 的依据", key=f"{key}_stable_ref")
        cycle = st.number_input("须覆盖的最短过渡期（年，退出即稳定为 0）", min_value=0, key=f"{key}_cycle")
        st.markdown("**历史盈利与股权现金流**")
        earnings = editor({"profit": "归母利润 N", **BRIDGE}, HISTORY_PERIODS, None, f"{key}_past_e")
        capital = editor(CAPITAL, HISTORY_PERIODS, None, f"{key}_past_f")
        operating = editor({"operating_cash": "经营现金流净额", "operating_adjustment": "归属、利息、租赁等补差 (±)"},
                           HISTORY_PERIODS, None, f"{key}_past_cfo")
        confirmed = st.checkbox("已核对以上资料、各情景的股本权利和完整更新周期", key=f"{key}_confirmed")
    return shares, cash_flow, stability, confirmed, cycle, pd.concat([earnings, capital, operating], axis=1)


def calculate_review(inputs):
    if inputs is None:
        return ReviewEvidence(example=True)
    shares, cash_flow, stability, confirmed, cycle, rows = inputs
    history = []
    for period, row in rows.dropna().iterrows():
        finite(row.new_borrowing, "历史新增借款", minimum=0)
        finite(row.repayment, "历史偿还本金", minimum=0)
        adjusted = EarningsAdjustments(**row[list(BRIDGE)].to_dict()).apply(row.profit)
        budget = BudgetYear(adjusted, row.depreciation, row.capex, row.working_capital,
                            row.new_borrowing - row.repayment, row.other_cash, row.book_tax - row.cash_tax)
        history.append(HistoryCheck(period, row.profit, budget, row.operating_cash, row.operating_adjustment))
    return ReviewEvidence(shares, cash_flow, stability, tuple(history), confirmed, cycle)


def _example_rows(years):
    # The legacy illustration has only E, no verified breakdown or cash tax timing.
    return [{**asdict(year), "repayment": 0, "new_borrowing": 0} for year in years]


def cash_inputs(years, scenario, example, key, modeled):
    case = tencent_cash_inputs(scenario) if example else None
    default = _example_rows(case[0]) if case else None
    preset = case[2] if case else {}
    terminal = case[1] if case else None
    profits = PROFIT_DRIVERS if modeled else {"profit": "归母利润 N"}
    st.markdown("**盈利与每股口径**")
    earnings = editor({**profits, "earnings": "直接输入 E（仅试算，与逐项调整二选一）"}, years, default, key)
    with st.expander("N 到 E 逐项调整", expanded=not example):
        bridge = editor(BRIDGE, years, None, f"{key}_adjustments")
    shares = editor(SHARES, years, default, f"{key}_equity")
    st.markdown("**资本预算与分配**")
    capital_fields = CAPITAL.copy()
    if example:
        del capital_fields["book_tax"], capital_fields["cash_tax"]
        capital_fields["tax_adjustment"] = "税差假设"
    capital = editor(capital_fields, years, default, f"{key}_capital")
    funds = editor(FUNDS, years, default, f"{key}_funds")
    rows = pd.concat([earnings, bridge, shares, capital, funds], axis=1)
    cols = st.columns(3)
    settings = {
        "opening_balance": _number(cols[0], "期初实际余额 B实", preset.get("opening_balance"), f"{key}_b"),
        "opening_adjustment": _number(cols[1], "期初估值调节 B − B实", 0.0 if case else None, f"{key}_adjust"),
    }
    allow_borrowed = cols[2].checkbox("允许新增借款用于派息", key=f"{key}_borrow")
    st.markdown("**卖出日与稳定期**")
    cols = st.columns(3)
    settings.update({
        "exit_shares": _number(cols[0], "退出对应股数", preset.get("exit_shares"), f"{key}_shares"),
        "exit_fx": _number(cols[1], "退出汇率 x", preset.get("exit_fx"), f"{key}_fx"),
        "independent_assets": _number(cols[2], "退出时其他独立净权益", preset.get("independent_assets"), f"{key}_z"),
    })
    cols = st.columns(3)
    settings["realization"] = _number(cols[0], "余额实现比例 q (%)", preset["realization"] * 100 if case else None,
                                      f"{key}_q")
    cost = _number(cols[1], "股权资本成本 k (%)", terminal.cost * 100 if case else None, f"{key}_k")
    new_return = _number(cols[2], "新增股权投资回报率 R (%)", terminal.return_on_new_equity * 100 if case else None,
                         f"{key}_r")
    with st.expander("退出后逐年预算 · 末两行为候选稳定年 Y+1、Y+2", expanded=not example):
        post = editor(POST_EXIT, 2, None, f"{key}_post", dynamic=True)
    with st.expander("无预算时的假设试算", expanded=example):
        direct = _number(st, "首个稳定年可持续盈利 E", terminal.earnings if case else None, f"{key}_e")
        transition = st.text_input("过渡期 FCFE（按年，逗号分隔，可空）", key=f"{key}_transition")
    return rows, settings, allow_borrowed, cost, new_return, post, direct, transition


def _cash_year(row, origin):
    row = row.copy()
    direct = row.pop("earnings")
    fields = {name: row.pop(name) for name in BRIDGE}
    if pd.isna(direct):
        adjustments = EarningsAdjustments(**fields)
        direct = None
    elif any(pd.notna(value) for value in fields.values()):
        raise ValueError("直接输入 E 和 N 到 E 逐项调整不能同时使用")
    else:
        adjustments = None
    for name in ("quoted_dividend", "dividend_fx"):
        if pd.isna(row[name]):
            row[name] = None
    if origin is not None:
        row["profit"] = _profit(row, origin)
        for name in PROFIT_DRIVERS:
            del row[name]
    row["dividend_tax"] /= 100
    borrowing = row["new_borrowing"] - finite(row.pop("repayment"), "偿还本金", minimum=0)
    return CashYear(**row, borrowing=borrowing, earnings=direct, adjustments=adjustments)


def transition_flows(text):
    if not text.strip():
        return ()
    return tuple(finite(value, "过渡 FCFE") for value in text.replace("，", ",").split(","))


def calculate_cash(inputs, origin=None):
    rows, settings, allow_borrowed, cost, new_return, post, direct, transition = inputs
    if (rows.isna().all().all() and post.isna().all().all() and not transition.strip()
            and all(value is None for value in (*settings.values(), cost, new_return, direct))):
        return None
    if any(value is None for value in (*settings.values(), cost, new_return)):
        raise ValueError("期初余额或退出参数未填齐")
    budgets = ()
    if not post.isna().all().all():
        if direct is not None or transition.strip():
            raise ValueError("逐年预算与直接试算不可同时使用")
        if len(post) < 2 or post.isna().any().any():
            raise ValueError("预算须逐年填齐到 Y+2，最后两行为候选稳定年")
        budgets = tuple(BudgetYear(**row) for row in post.to_dict("records"))
        direct = budgets[-2].earnings
        extra = tuple(row.fcfe for row in budgets[:-2])
    else:
        extra = transition_flows(transition)
    terminal = Terminal(finite(direct, "首个稳定年盈利 E"), cost / 100, new_return / 100, extra)
    years = [_cash_year(row, origin) for row in rows.to_dict("records")]
    return linked_cash_flow(years, terminal, **{**settings, "realization": settings["realization"] / 100},
                            allow_borrowed_dividends=allow_borrowed, budgets=budgets)
