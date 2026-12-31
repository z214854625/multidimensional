import csv
from dataclasses import replace
from datetime import date, datetime, timedelta
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import Mock, call, patch
from zipfile import ZipFile

from lxml import html
import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

from core.stock_quotes import CHINA_TZ
from core.stock_valuation import five_prices, reverse_price
from core.valuation_comparison import (
    BENCHMARKS, comparison_paths, critical_cost, dual_limit, joint_stress, reprice, return_at_cost,
)
from core.valuation_estimates import FinancialHistory, Period, Risk, estimate
from core.valuation_forecast import FiscalEvidence, linked_return_for_sale, projected_terminal
from core.valuation_history import _market_pe, parse_a_history, parse_foreign_history
from core.valuation_market import Fx, Listing, Quote, Report, Universe
from core.valuation_report import build_report, report_csv, report_html, reports_zip
from core.valuation_risk import (
    ERP_SOURCE, _foreign_weekly, _sina_weekly, matched_returns, parse_premiums, premiums, risk_inputs, risk_windows,
)
from core.valuation_screen import IndependentConfig, estimate_universe, filter_matches, projected_paths, screen_universe


DAY = date(2026, 12, 29)
END = date(2025, 12, 31)
STAMP = datetime(2026, 12, 29, 15, tzinfo=CHINA_TZ)
PAGE = Path(__file__).resolve().parents[1] / "views" / "valuation.py"
ERP_HTML = b"""<p>Last updated: January 5, 2026</p><table>
    <tr><th>Country</th><th>Equity Risk Premium</th></tr>
    <tr><td>China</td><td>5.2%</td></tr></table>"""


def history(growth=0.08, payout=0.3):
    periods = []
    for year in range(2016, 2026):
        earnings = 100 * (1 + growth) ** (year - 2025)
        for q, (month, last) in enumerate([(3, 31), (6, 30), (9, 30), (12, 31)], 1):
            end = date(year, month, last)
            profit = earnings * q / 4
            periods.append(Period(end, end + timedelta(days=25), q, profit * 10, profit, profit, profit / 10,
                                  earnings * 5, profit * payout if payout is not None else None, profit * 1.5, profit / 10))
    return periods


def risk():
    pairs = tuple((DAY - timedelta(weeks=i + 1), DAY - timedelta(weeks=i), 0.01, 0.02)
                  for i in range(105, 0, -1))
    return Risk("沪深300", "sh600519", "前复权周线", 0.02, DAY, 0.06, DAY, 1.1, pairs)


def universe():
    listings = tuple(Listing(c, c, "sh" + c, c) for c in ("600519", "600900"))
    reports = {m.code: Report(10, "CNY", END, END + timedelta(days=25), "年报扣非基本 EPS", "工业", False)
               for m in listings}
    quotes = {m.code: Quote(90, STAMP, "CNY") for m in listings}
    return Universe(listings, "test", DAY), quotes, reports


@pytest.fixture(autouse=True)
def isolate_scan_archive(tmp_path, monkeypatch):
    monkeypatch.setattr("core.valuation_snapshot.ARCHIVE", tmp_path)


def test_ttm_growth_and_lagged_investment_ignore_future_disclosures():
    periods = history()
    periods += [Period(date(2026, 3, 31), date(2026, 4, 30), 1, 270, 27, 27, 2.7, operating=40.5, capex=2.7),
                Period(date(2026, 6, 30), DAY + timedelta(days=1), 2, 500, 999, 999, 99.9)]
    data = estimate(periods, END, DAY, 5, risk())
    assert data.rolling[-1].eps == pytest.approx((100 + 27 - 25) / 10)
    assert data.rolling[-1].end == date(2026, 3, 31)
    assert len(data.rolling) == 20
    assert data.drivers.demand["base"] == pytest.approx(0.08)
    assert 0.01 < data.values["base"] < 0.08
    assert data.values["cost"] == pytest.approx(0.086)
    assert data.values["new_return"] == data.values["cost"]
    assert data.statistics("new_return")[1] == pytest.approx(1.08 / 5)
    assert data.values["payout"] == pytest.approx(0.3)
    assert data.statistics("base")[2] == 20
    assert len(data.years) == 5


def test_profit_shocks_change_eps_diagnostics_but_not_revenue_demand():
    rows = history()
    for i, row in enumerate(rows):
        if row.end.year in (2020, 2022, 2024):
            rows[i] = replace(row, recurring=row.recurring * 0.7)
    data = estimate(rows, END, DAY, 5)
    samples = pd.Series([r.growth for r in data.rolling])
    assert samples.quantile(0.25) < 0
    assert data.drivers.demand == pytest.approx(estimate(history(), END, DAY, 5).drivers.demand)
    assert data.drivers.demand["conservative"] == pytest.approx(0.04)
    assert data.drivers.demand["stress"] == 0
    assert "repair" not in data.values
    assert data.values["base"] >= data.values["conservative"] >= data.values["stress"]


def test_investment_uses_cash_when_available_and_does_not_cherry_pick_equity():
    rows = [replace(p, capex=p.net * 0.7, depreciation=p.net * 0.3,
                    working_capital=p.net * 0.2, borrowing=p.net * 0.1) for p in history()]
    data = estimate(rows, END, DAY, 5)
    assert data.statistics("new_return")[1] == pytest.approx(0.08 / 0.5)
    assert "new_return" not in data.values
    assert data.investments[-1].cash == pytest.approx(100 / 1.08 * 0.5)
    assert "代理" not in data.reasons["new_return"]
    invalid = estimate([replace(p, borrowing=p.net) for p in rows], END, DAY, 5)
    assert "new_return" not in invalid.values
    assert all(i.rate is None for i in invalid.investments)
    proxy = estimate([replace(p, borrowing=None) for p in rows], END, DAY, 5)
    assert "代理" in proxy.reasons["new_return"]
    assert proxy.statistics("new_return")[1] == pytest.approx(1.08 / 5)


def test_weekly_prices_adjust_before_split_and_check_security():
    with patch("core.valuation_risk._get") as request:
        request.return_value.json.return_value = [
            {"day": "2026-12-04", "close": "100"}, {"day": "2026-12-11", "close": "52"},
        ]
        request.return_value.text = ('var sh600519qfq={"total":2,"data":[{"d":"2026-12-11","f":"1"},'
                                     '{"d":"1900-01-01","f":"2"}]};')
        prices, _ = _sina_weekly("sh600519")
        assert [price for _, price in prices] == [50, 52]
        with pytest.raises(ValueError, match="代码"):
            _sina_weekly("sh600900")
        request.return_value.json.return_value = {"chart": {"result": [{
            "meta": {"symbol": "0700.HK", "exchangeTimezoneName": "Asia/Hong_Kong"},
            "timestamp": [int(STAMP.timestamp())], "indicators": {"adjclose": [{"adjclose": [42]}]},
        }]}}
        assert _foreign_weekly("hk00700")[0] == [(date(2027, 1, 1), 42)]
        with pytest.raises(ValueError, match="代码"):
            _foreign_weekly("usMSFT")


def test_missing_and_loss_periods_are_not_given_uniform_defaults_or_fake_zeroes():
    data = estimate(history(payout=None), END, DAY, 5)
    assert data.missing({}) == ["payout", "cost"]
    assert not data.years
    assert estimate(history(payout=0), END, DAY, 5).values["payout"] == 0
    with pytest.raises(ValueError, match="缺少派息率"):
        IndependentConfig().resolve(data)
    with pytest.raises(ValueError, match="股权资本成本"):
        IndependentConfig(overrides={"cost": 0.01})
    short = estimate(history()[-6:], END, DAY, 5)
    assert short.missing({}) == ["base", "conservative", "stress", "payout", "cost"]
    with pytest.raises(ValueError, match="滚动 EPS"):
        estimate([*history()[:-1], replace(history()[-1], recurring=-1)], END, DAY, 5)
    flat = estimate([replace(p, equity=100) for p in history()], END, DAY, 5)
    assert "new_return" not in flat.values
    assert "cost" not in flat.with_risk(replace(risk(), premium_date=DAY + timedelta(days=1)), DAY).values


def test_independent_screen_same_eps_different_threshold_and_individual_priority():
    pool, quotes, reports = universe()
    inputs = {"600519": estimate(history(), END, DAY, 5, risk()),
              "600900": estimate(history(0.03), END, DAY, 5, risk())}
    config = IndependentConfig(overrides={"payout": 0.4})
    changes = {("A", "600519"): {"payout": 0.0}}
    stocks, skipped, _ = screen_universe("A", pool, quotes, reports, {}, config, inputs, changes)
    assert skipped.empty and stocks.start_eps.tolist() == [10, 10]
    assert stocks.param_payout.tolist() == [0, 0.4]
    assert stocks.threshold.nunique() == 2
    for row in stocks.itertuples():
        effective = config.resolve(inputs[row.code], changes.get(("A", row.code)))
        paths, _ = projected_paths(row.start_eps, effective)
        assert row.threshold == five_prices(paths, effective.target, effective.floor)["dual"]
    assert inputs["600519"].values["payout"] == pytest.approx(0.3)
    stocks, skipped, _ = screen_universe("A", pool, quotes, reports, {}, config, {})
    assert stocks.empty and skipped["原因"].str.contains("待核验").all()


def test_matching_and_risk_provider_headers_dates_and_drops():
    dates = [DAY - timedelta(weeks=n) for n in range(120, 0, -1)]
    stock = {t: 100 + 0.2 * i + i % 2 for i, t in enumerate(dates)}
    beta, pairs = matched_returns(stock, stock)
    assert beta == pytest.approx(1) and len(pairs) == 119
    gap = {k: v for k, v in stock.items() if k != dates[30]}
    assert len(matched_returns(gap, stock)[1]) == 117
    with pytest.raises(ValueError, match="104"):
        matched_returns(dict(list(stock.items())[:100]), stock)
    html = b"""<p>Last updated: January 5, 2026</p><table><tr><td>Country</td>
              <td>Country Risk Premium</td><td>Equity Risk  Premium</td></tr>
              <tr><td>China</td><td>1.12%</td><td>5.2%</td></tr></table>"""
    assert parse_premiums(html, DAY)["China"][0] == pytest.approx(0.052)
    with pytest.raises(ValueError, match="日期"):
        parse_premiums(html, END)


def test_same_day_risk_inputs_request_new_premiums_treasury_and_weekly_prices():
    friday = DAY - timedelta(days=4)
    with (
        patch("core.valuation_risk._get") as source,
        patch("core.valuation_risk._em_pages") as yields,
        patch("core.valuation_risk._sina_weekly") as weekly,
    ):
        for n in (1, 2):
            source.return_value.content = f"""<p>Last updated: January 5, 2026</p><table>
                <tr><td>Country</td><td>Equity Risk Premium</td></tr>
                <tr><td>China</td><td>{5 + n}%</td></tr></table>""".encode()
            yields.return_value = [{"SOLAR_DATE": DAY.isoformat(), "EMM00166466": n}]
            weekly.return_value = [(friday, 4000 + n)], "指数周线"
            _, prices, rate, _, premium, _ = risk_inputs("A", "CNY", DAY)
            assert prices[friday] == 4000 + n
            assert rate == pytest.approx(n / 100)
            assert premium == pytest.approx((5 + n) / 100)
        assert source.call_count == yields.call_count == weekly.call_count == 2


def test_premium_transient_failures_retry_with_longer_timeout_without_reusing_success():
    busy = requests.HTTPError(response=Mock(status_code=503))
    with (
        patch("core.valuation_market.requests.get", side_effect=[
            requests.ConnectTimeout(), busy, Mock(content=ERP_HTML), *[requests.ReadTimeout()] * 3,
        ]) as get,
        patch("core.valuation_risk.sleep") as pause,
    ):
        assert premiums(DAY)["China"] == (pytest.approx(0.052), date(2026, 1, 5))
        with pytest.raises(ValueError, match="市场风险溢价请求超时.*3 次"):
            premiums(DAY)
        assert get.call_args_list == [call(ERP_SOURCE, timeout=(8, 12))] * 6
        assert pause.call_args_list == [call(0.5), call(1.0)] * 2


@pytest.mark.parametrize("response,message", [
    (requests.HTTPError(response=Mock(status_code=404)), "HTTP 404"),
    (requests.exceptions.SSLError("SSL"), "安全连接失败"),
    (Mock(content=ERP_HTML.replace(b"2026", b"2024")), "日期缺失或超期"),
    (Mock(content=ERP_HTML.replace(b"January", b"BadMonth")), "日期格式异常"),
    (Mock(content=ERP_HTML.replace(b"China", b"Hong Kong")), "China"),
    (Mock(content=ERP_HTML.replace(b"Equity Risk", b"Country Risk")), "未取得"),
])
def test_invalid_premium_sources_do_not_retry_or_substitute_other_values(response, message):
    with (
        patch("core.valuation_risk._get", side_effect=[response]) as get,
        patch("core.valuation_risk.sleep") as pause,
        patch("core.valuation_risk.treasury") as yields,
    ):
        with pytest.raises(ValueError, match=message):
            risk_inputs("A", "CNY", DAY)
        assert get.call_count == 1
        pause.assert_not_called()
        yields.assert_not_called()


def test_a_history_dividends_require_implementation_by_session_and_deduplicate():
    base = {"SECURITY_CODE": "600519", "REPORT_DATE": "2025-12-31", "NOTICE_DATE": "2026-03-12",
            "CURRENCY": "CNY", "TOTALOPERATEREVE": 1000, "PARENTNETPROFIT": 100, "KCFJCXSYJLR": 80, "EPSJB": 2}
    plan = {**base, "ASSIGN_PROGRESS": "实施分配", "EX_DIVIDEND_DATE": "2026-04-12", "TOTAL_SHARES": 50,
            "PRETAX_BONUS_RMB": 5}
    interim = {**plan, "REPORT_DATE": "2025-06-30", "EX_DIVIDEND_DATE": "2025-09-30",
               "NOTICE_DATE": "2025-09-10", "PRETAX_BONUS_RMB": 1}
    rows = parse_a_history([base, {**base, "NOTICE_DATE": "2027-01-01"}], [], [],
                           [plan, plan, interim, {**plan, "IMPL_PLAN_PROFILE": "特别股息", "PRETAX_BONUS_RMB": 8}], DAY)
    assert len(rows["600519"]) == 1
    period = rows["600519"][0]
    assert period.paid == 30 and period.shares == 50 and period.recurring == 80
    for incomplete in [[], [{**plan, "ASSIGN_PROGRESS": "董事会预案"}], [{**plan, "EX_DIVIDEND_DATE": "2027-01-01"}]]:
        assert parse_a_history([base], [], [], incomplete, DAY)["600519"][0].paid is None


def test_a_shares_reconcile_restated_and_original_eps_once_and_reject_ambiguity():
    common = {"SECURITY_CODE": "002463", "CURRENCY": "CNY", "PARENTNETPROFIT": 101,
              "KCFJCXSYJLR": 80, "EPSJB": 1, "EPSKCJB": 0.8}
    original = {**common, "REPORT_DATE": "2020-06-30", "NOTICE_DATE": "2020-08-26"}
    restated = {**common, "REPORT_DATE": "2021-06-30", "NOTICE_DATE": "2021-08-27", "EPSKCJB": 80 / 110}
    plan = {**common, "REPORT_DATE": "2020-12-31", "ASSIGN_PROGRESS": "实施分配",
            "NOTICE_DATE": "2021-07-08", "EX_DIVIDEND_DATE": "2021-07-16", "TOTAL_SHARES": 100,
            "BONUS_IT_RATIO": 1, "PRETAX_BONUS_RMB": 2}
    change = {"SECURITY_CODE": "002463", "END_DATE": "2021-07-16", "NOTICE_DATE": "2021-07-08",
              "CHANGE_REASON": "转增股上市", "TOTAL_SHARES": 110, "TOTAL_SHARES_CHANGE": 10}
    split = {**change, "END_DATE": "2022-04-01", "NOTICE_DATE": "2022-03-30",
             "CHANGE_REASON": "拆股", "TOTAL_SHARES": 220, "TOTAL_SHARES_CHANGE": 110}
    future = {**split, "END_DATE": "2027-04-01"}
    a, b = parse_a_history([original, restated], [], [], [plan, plan], DAY, [change, split, future])["002463"]
    assert a.shares == pytest.approx(220)
    assert b.shares == pytest.approx(220)
    assert a.share_factor == pytest.approx(2.2) and b.share_factor == pytest.approx(2)
    bad = parse_a_history([original], [], [], [{**plan, "BONUS_IT_RATIO": 0.1}], DAY)["002463"][0]
    assert bad.shares is None and "剔除" in bad.share_basis
    assert replace(bad, verified_shares=102).shares == 102


def test_share_corrections_rebuild_eps_without_losing_risk_or_modifying_original():
    inputs = estimate(history(), END, DAY, 5, risk())
    with pytest.raises(ValueError, match="披露来源"):
        inputs.verify_shares({END: (11, "")}, END, DAY)
    updated = inputs.verify_shares({END: (11, "财报附注 P30")}, END, DAY)
    assert updated.risk is inputs.risk
    assert updated.rolling[-1].eps == pytest.approx(100 / 11)
    assert inputs.rolling[-1].eps == 10
    restored = updated.verify_shares({}, END, DAY)
    assert restored.rolling == inputs.rolling


def test_fiscal_completion_separates_flat_quarter_diagnostic_from_forecast_and_ttm_cash():
    periods = history() + [
        Period(date(2026, 6, 30), date(2026, 8, 25), 2, 570, 57, 57, 5.7),
        Period(date(2026, 9, 30), date(2026, 10, 25), 3, 950, 95, 95, 9.5,
               operating=20, capex=90, borrowing=250),
    ]
    data = estimate(periods, END, DAY, 5, risk())
    start = data.drivers.start
    assert start.year == 2026
    assert data.drivers.outlook.flat_profit == 133
    assert data.rolling[-1].profit == 120
    assert start.profit == pytest.approx(95 + 95 / 3)
    assert start.profit != data.drivers.outlook.flat_profit
    assert [w.ratio for w in data.coverage[:3]] == pytest.approx([1.4 / 0.3] * 3)
    assert data.coverage[-2].cash == -70
    assert data.coverage[-1].cash == pytest.approx(-35)
    assert data.coverage[-1].borrowing is None
    cfg = IndependentConfig(overrides={"payout": 0.8}).resolve(data)
    first = cfg.plans["base"][0]
    assert first.planned > 0 and first.available < 0 and first.dividend == 0 and first.shortfall > 0
    assert all(y.dividend == 0 for y in cfg.plans["base"] if y.shortfall > 0)
    missing = estimate(periods[:-1] + [replace(periods[-1], capex=None)], END, DAY, 5, risk())
    assert missing.coverage[-1].cash is None
    assert missing.missing({}) == ["payout"]


def test_recurring_payout_and_multiple_cash_windows_limit_planned_distributions():
    periods = [replace(p, recurring=p.net * 0.8, dps=0.5,
                       operating=p.net * (0.14 if p.end.year >= 2024 else 1.5)) for p in history()]
    data = estimate(periods, END, DAY, 5, risk())
    assert data.values["payout"] == pytest.approx(0.3 / 0.8)
    assert data.coverage[0].ratio > data.coverage[1].ratio > data.coverage[2].ratio
    assert data.coverage[2].ratio == pytest.approx(0.04 / 0.3)
    assert data.drivers.cash_limit == pytest.approx(0.04 / 0.8)
    plan = IndependentConfig().resolve(data).plans["base"]
    for year, p in enumerate(plan, 1):
        assert p.dividend <= p.eps * 0.05 + 1e-10
        assert p.dividend <= 0.5 * 1.01**year
        assert p.dividend < p.planned


def test_fade_overrides_repair_eligibility_transition_fx_and_reverse_consistency():
    inputs = estimate(history(0.35), END, DAY, 5, risk())
    cfg = IndependentConfig().resolve(inputs, {"cost": 0.11})
    assert cfg.new_return == cfg.cost == 0.11
    assert "repair" not in cfg.plans
    assert 0 < cfg.growth[0] < 0.35
    assert cfg.plans["base"][0].growth > cfg.plans["base"][-1].growth
    paths, terminals = projected_paths(inputs.drivers.start.eps / 0.8, cfg)
    assert five_prices(paths, 0.08, 0.06)["repair"] is None
    y = cfg.plans["base"][-1]
    path, terminal = paths["base"], terminals["base"]
    assert path.eps[-1] == pytest.approx(y.eps / 0.8)
    assert path.dividends[-1] == pytest.approx(y.dividend / 0.8)
    assert path.years == 5 and len(terminal.transition) == 2
    assert terminal.earnings == pytest.approx(path.eps[-1] * 1.01**3)
    reversed_ = reverse_price(path, path.value(cfg.target), cfg.target, terminal=terminal)
    assert reversed_["stable_fcfe"] == pytest.approx(terminal.first_fcfe)
    assert reversed_["new_equity_return"] == pytest.approx(cfg.new_return)
    manual = IndependentConfig(overrides={"cost": 0.1, "base": 0.0, "repair": 0.0})
    equal = manual.resolve(inputs, {"new_return": 0.15})
    assert equal.new_return == 0.15 and "repair" not in equal.plans
    assert all(y.eps == inputs.drivers.start.eps for y in equal.plans["base"])
    repair = manual.resolve(inputs, {"repair": 0.12})
    assert repair.plans["repair"][0].growth == pytest.approx(0.12)
    weakened = estimate([replace(p, recurring=p.net * 0.7) if p.end == END else p for p in history()], END, DAY, 5)
    assert weakened.values["repair"] > weakened.values["base"]


def test_capm_windows_recompute_recent_betas_and_r_squared_not_from_rounded_returns():
    pairs = tuple((DAY - timedelta(weeks=i + 1), DAY - timedelta(weeks=i),
                   (2 if i < 52 else 1) * (-1)**i * 0.01, (-1)**i * 0.01) for i in reversed(range(152)))
    windows = list(risk_windows(replace(risk(), returns=pairs)))
    assert [row[0] for row in windows] == [152, 104, 52]
    assert windows[2][3:] == pytest.approx((2, 1, 0.14))
    assert windows[1][3] == pytest.approx(1.5)
    assert windows[0][4] < 1
    assert list(risk_windows(risk()))[-1][3:] == (None, None, None)


def test_foreign_fiscal_dates_and_currency_match():
    row = {"SECURITY_CODE": "AAPL", "SECUCODE": "AAPL.O", "REPORT_DATE": "2025-09-27",
           "START_DATE": "2024-09-29", "NOTICE_DATE": "2025-10-30", "DATE_TYPE_CODE": "001",
           "CURRENCY_ABBR": "USD", "DILUTED_EPS": 4, "PARENT_HOLDER_NETPROFIT": 200}
    items = [{**row, "STD_ITEM_CODE": "007005", "AMOUNT": -30},
             {**row, "STD_ITEM_CODE": "004013999", "AMOUNT": 100, "CURRENCY_ABBR": "CAD"}]
    records = parse_foreign_history("US", [row, {**row, "DATE_TYPE_CODE": "007"}], items, DAY, {"AAPL": "USD"})
    assert len(records["AAPL"]) == 1
    assert records["AAPL"][0].paid == 30 and records["AAPL"][0].equity is None


def test_failure_in_risk_data_is_not_a_uniform_fallback():
    pool, quotes, reports = universe()
    periods = {m.code: history() for m in pool.members}
    with patch("core.valuation_screen.risk_inputs", side_effect=ValueError("服务不可用")):
        estimates, warnings = estimate_universe("A", pool, quotes, reports, IndependentConfig(),
                                                lambda *_: periods, lambda *_: None)
    assert "服务不可用" in warnings[0]
    assert all(e.missing({}) == ["cost"] for e in estimates.values())
    assert all(e.reasons["cost"] == "服务不可用" for e in estimates.values())


def test_retry_failed_risk_group_preserves_snapshot_and_manual_inputs():
    pool, quotes, reports = universe()
    with (
        patch("core.valuation_market.fetch_board", return_value=pool) as listing,
        patch("core.valuation_market.fetch_quotes", return_value=(quotes, 0)) as prices,
        patch("core.valuation_market.fetch_reports", return_value=reports) as annual,
        patch("core.valuation_history.fetch_periods", return_value={code: history() for code in reports}) as periods,
        patch("core.valuation_risk._get", side_effect=requests.ConnectTimeout("HTTPSConnectionPool")) as get,
        patch("core.valuation_risk.sleep"),
        patch("core.valuation_risk.treasury", return_value=(0.02, DAY)),
        patch("core.valuation_risk.weekly", return_value=({}, "指数周线")),
        patch("core.valuation_screen.fetch_risk", return_value=risk()) as per_stock,
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        page.button[0].click().run()
        first = page.session_state["valuation_scan"]
        assert not page.exception and first["stocks"].empty and get.call_count == 3
        assert "市场风险溢价请求超时" in page.warning[0].value and "HTTPSConnectionPool" not in page.warning[0].value
        assert first["skipped"]["详情"].str.contains("请求超时").all()
        per_stock.assert_not_called()
        page.query_params["stock"] = "A:600519"
        page.run()
        next(w for w in page.number_input if w.key.endswith("_payout")).set_value(0.0)
        next(b for b in page.button if b.label == "更新本股估值").click().run()
        next(b for b in page.button if b.label == "返回筛选结果").click().run()
        page.button(key="retry_risk_A_CNY").click().run()
        assert get.call_count == 6 and page.session_state["valuation_scan"]["stocks"].empty
        get.side_effect = None
        get.return_value.content = ERP_HTML
        page.button(key="retry_risk_A_CNY").click().run()
        assert not page.exception and not page.error and not page.warning
        saved = page.session_state["valuation_scan"]
        assert not saved["risk_failures"] and saved["time"] == first["time"]
        assert saved["stocks"].set_index("code").param_payout.to_dict() == pytest.approx({"600519": 0, "600900": 0.3})
        assert saved["skipped"].empty and "risk_updated" in saved
        assert first["inputs"]["A"][3]["600519"].risk is None
        assert listing.call_count == prices.call_count == annual.call_count == periods.call_count == 1
        assert get.call_count == 7 and per_stock.call_count == 2
        assert all(c.args[2][4] == pytest.approx(0.052) for c in per_stock.call_args_list)


def test_retry_one_currency_does_not_refetch_or_reprice_another_group():
    members = tuple(Listing(c, c, "hk" + c, c) for c in ("00700", "09988"))
    quotes = {m.code: Quote(90, STAMP, "HKD") for m in members}
    reports = {m.code: Report(10, currency, END, None, "年报 EPS", "工业", False)
               for m, currency in zip(members, ("CNY", "HKD"))}
    with (
        patch("core.valuation_market.fetch_catalog", return_value=Universe(members, "test", DAY)),
        patch("core.valuation_market.fetch_quotes", return_value=(quotes, 0)),
        patch("core.valuation_market.fetch_reports", return_value=reports),
        patch("core.valuation_market.fetch_fx", return_value={"HKD": Fx(0.9, STAMP)}) as forex,
        patch("core.valuation_history.fetch_periods", return_value={code: history() for code in reports}),
        patch("core.valuation_screen.risk_inputs", side_effect=[(), ValueError("港币国债缺失"), ()]) as common,
        patch("core.valuation_screen.fetch_risk", side_effect=[risk(), replace(risk(), beta=1.4)]) as per_stock,
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        page.selectbox(key="valuation_scope").set_value("all").run()
        page.multiselect(key="valuation_markets").set_value(["HK"]).run()
        page.button[0].click().run()
        first = page.session_state["valuation_scan"]["stocks"]
        assert first.code.tolist() == ["00700"]
        page.button(key="retry_risk_HK_HKD").click().run()
        assert not page.exception and not page.error and not page.warning
        updated = page.session_state["valuation_scan"]["stocks"].set_index("code")
        assert updated.loc["00700", "threshold"] == first.iloc[0].threshold
        assert updated.loc["09988", "param_cost"] == pytest.approx(0.02 + 1.4 * 0.06)
        assert [c.args[1] for c in common.call_args_list] == ["CNY", "HKD", "HKD"]
        assert [c.args[0] for c in per_stock.call_args_list] == ["hk00700", "hk09988"]
        forex.assert_called_once()


@pytest.mark.parametrize("scope", ["sh", "all"])
def test_identical_rescans_refetch_inputs_and_failed_scan_does_not_reuse_results(scope):
    pool, quotes, reports = universe()
    provider = "fetch_board" if scope == "sh" else "fetch_catalog"
    with (
        patch(f"core.valuation_market.{provider}", return_value=pool) as listing,
        patch("core.valuation_market.fetch_quotes", return_value=(quotes, 0)) as prices,
        patch("core.valuation_market.fetch_reports", return_value=reports) as annual,
        patch("core.valuation_history.fetch_periods", return_value={code: history() for code in reports}) as periods,
        patch("core.valuation_screen.risk_inputs", return_value=()) as common,
        patch("core.valuation_screen.fetch_risk", return_value=risk()) as risks,
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        if scope == "all":
            page.selectbox(key="valuation_scope").set_value(scope).run()
            page.multiselect(key="valuation_markets").set_value(["A"]).run()
        page.button[0].click().run()
        assert not page.exception and not page.error
        first = page.session_state["valuation_scan"]["stocks"].iloc[0]
        assert first.price == 90 and first.param_payout == pytest.approx(0.3)
        page.radio(key="valuation_filter_direction").set_value("全部已估值").run()
        page.text_input(key="valuation_filter_query").set_value("600519").run()
        assert listing.call_count == prices.call_count == annual.call_count == periods.call_count == common.call_count == 1

        prices.return_value = ({**quotes, "600519": Quote(95, STAMP + timedelta(seconds=5), "CNY")}, 0)
        annual.return_value = {**reports, "600519": replace(reports["600519"], eps=11)}
        periods.return_value = {**periods.return_value, "600519": history(payout=0.4)}
        page.button[0].click().run()
        assert not page.exception and not page.error
        second = page.session_state["valuation_scan"]["stocks"].iloc[0]
        assert second.price == 95 and second.report_eps == 11
        assert second.param_payout == pytest.approx(0.4) and second.threshold != first.threshold
        assert page.dataframe[0].value["行情价"].tolist() == [95]
        assert listing.call_count == prices.call_count == annual.call_count == periods.call_count == common.call_count == 2
        assert risks.call_count == 4

        listing.side_effect = ValueError("数据源不可用")
        page.button[0].click().run()
        assert not page.exception and "数据源不可用" in page.warning[0].value
        assert page.session_state["valuation_scan"]["stocks"].empty
        assert not page.dataframe


@pytest.mark.parametrize("outcome", ["updated", "failed", "new_session"])
def test_long_scan_uses_only_final_quotes_for_the_same_trading_day(outcome):
    pool, quotes, reports = universe()
    latest = STAMP + timedelta(minutes=2)
    refresh = {
        "updated": ({"600519": Quote(99, latest, "CNY"),
                     "600900": Quote(89, STAMP - timedelta(minutes=1), "CNY")}, 0),
        "failed": ({}, 1),
        "new_session": ({"600519": Quote(95, STAMP + timedelta(days=1), "CNY")}, 0),
    }[outcome]
    with (
        patch("core.valuation_market.QUOTE_REFRESH_SECONDS", 0),
        patch("core.valuation_market.fetch_board", return_value=pool),
        patch("core.valuation_market.fetch_quotes", side_effect=[(quotes, 0), refresh]) as prices,
        patch("core.valuation_market.fetch_reports", return_value=reports),
        patch("core.valuation_history.fetch_periods", return_value={code: history() for code in reports}) as periods,
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        page.number_input(key="valuation_auto_cost").set_value(10.0)
        page.button[0].click().run()
        assert not page.exception and not page.error
        assert prices.call_count == 2 and periods.call_count == 1
        stocks = page.session_state["valuation_scan"]["stocks"]
        if outcome == "updated":
            assert stocks.code.tolist() == ["600519"]
            stock = stocks.iloc[0]
            assert stock.price == 99 and stock.quote_time == latest.isoformat()
            assert stock.gap == pytest.approx(99 / stock.threshold - 1)
            assert "报价时间倒退" in page.warning[0].value
        else:
            assert stocks.empty
            assert ("行情请求失败" if outcome == "failed" else "交易日发生变化") in page.warning[0].value


def test_page_pending_to_valued_to_cleared_without_network_or_snapshot_drift():
    pool, quotes, reports = universe()
    periods = {"600519": history(), "600900": history(payout=None)}
    with (
        patch("core.valuation_market.fetch_board", return_value=pool),
        patch("core.valuation_market.fetch_quotes", return_value=(quotes, 0)) as fetch_quotes,
        patch("core.valuation_market.fetch_reports", return_value=reports),
        patch("core.valuation_history.fetch_periods", return_value=periods) as fetch_periods,
        patch("core.valuation_screen.risk_inputs", return_value=()),
        patch("core.valuation_screen.fetch_risk", return_value=risk()) as fetch_risk,
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        assert page.number_input(key="valuation_auto_new_return").value is None
        assert any("统一参数默认值：12.00%" in c.value for c in page.caption)
        page.number_input(key="valuation_auto_stress").set_value(0.0)
        page.button[0].click().run()
        assert not page.exception and not page.error
        original = page.session_state["valuation_scan"]["stocks"].iloc[0]
        assert original.param_stress == 0
        assert len(page.session_state["valuation_scan"]["stocks"]) == 1
        page.query_params["stock"] = "A:600900"
        page.run()
        assert not page.exception and "待核验" in page.warning[0].value
        assert page.get("download_button")[0].label == "导出待核验报告 HTML"
        pending = build_report(page.session_state["valuation_scan"], {
            "market": "A", "code": "600900", "report_code": "600900", "name": "600900",
        })
        pending_html = report_html(pending).decode()
        assert "待核验：派息率" in pending_html and "初筛门槛" not in pending_html
        assert "指数收益" in pending_html and "逐年计算" not in pending_html
        assert any("滚动股数" in frame.value for frame in page.dataframe)
        assert any("指数收益" in frame.value for frame in page.dataframe)
        next(x for x in page.number_input if x.key.endswith("_payout")).set_value(0.0)
        page.button[1].click().run()
        assert not page.exception and not page.warning
        stocks = page.session_state["valuation_scan"]["stocks"]
        assert [button.label for button in page.get("download_button")] == ["导出完整明细报告 HTML", "下载明细数据 CSV"]
        assert len(stocks) == 2 and stocks.threshold.iloc[0] == original.threshold
        assert stocks.param_payout.iloc[1] == 0
        sources = page.dataframe[0].value.set_index("参数")
        assert sources.loc["派息率", "来源"] == "个股覆盖"
        assert sources.loc["压力 EPS 年增", "来源"] == "批量覆盖"
        assert any("双门槛 = min" in c.value for c in page.caption)
        next(x for x in page.number_input if x.key.endswith("_payout")).set_value(None)
        page.button[1].click().run()
        assert len(page.session_state["valuation_scan"]["stocks"]) == 1
        next(x for x in page.number_input if x.key.endswith("_payout")).set_value(35.0)
        page.button[1].click().run()
        assert page.session_state["valuation_scan"]["stocks"].param_payout.iloc[1] == 0.35
        page.button[2].click().run()
        assert page.session_state["valuation_scan"]["individual"] == {}
        page.button[0].click().run()
        assert not page.exception
        assert fetch_periods.call_count == fetch_quotes.call_count == 1 and fetch_risk.call_count == 2


def test_report_preserves_all_scenarios_history_and_exact_snapshot_overrides():
    pool, quotes, reports = universe()
    estimates = {c: estimate(history(), END, DAY, 5, risk()) for c in quotes}
    config = IndependentConfig(overrides={"payout": 0.4, "stress": -0.1, "repair": 0.15})
    changes = {("A", "600519"): {"payout": 0.0}}
    snapshot = {"settings": config, "time": STAMP.isoformat(), "individual": changes,
                "inputs": {"A": (pool, quotes, reports, estimates)}, "scope": "000300"}
    stocks, _, _ = screen_universe("A", pool, quotes, reports, {}, config, estimates, changes)
    stock = stocks.iloc[0].to_dict()
    report = build_report(snapshot, stock)
    data = {s.title: s.tables for s in report.sections}
    annual = data["逐年计算"][0]
    totals = data["四情景现值（每股 CNY）"][0]
    assert len(annual) == 4 * config.years
    assert [t["经营情景"] for t in totals] == ["基准", "持续修复", "保守", "压力"]
    assert [t["年化折现率"].value for t in totals] == [0.08, 0.08, 0.06, 0.08]
    for item in totals:
        rows = [r for r in annual if r["经营情景"] == item["经营情景"]]
        assert [r["预测年"] for r in rows] == [1, 2, 3, 4, 5]
        assert all(r["每股股息"] == 0 for r in rows)
        assert sum(r["每股合计现值"] for r in rows) == pytest.approx(item["初筛上限"])
    assert min(totals[0]["初筛上限"], totals[2]["初筛上限"]) == stock["threshold"]
    assert sum(r["项目"] == "退出 PE" for r in data["退出估值"][0]) == 4
    assert sum(r["项目"] == "所需除息卖价" for r in data["现价反推与回报"][0]) == 4
    assert [len(rows) for rows in data["滚动盈利、分位数与季度财报"]] == [20, 40]
    assert len(data["股权资本成本 k · CAPM 与周收益"][2]) == len(risk().returns)
    assert len(data["历史增量回报 · 逐年配对"][0]) == 8
    assert len(data["历史分红与现金覆盖"][0]) == 10
    csv_rows = list(csv.reader(StringIO(report_csv(report).decode("utf-8-sig"))))
    assert ["初筛门槛", str(stock["threshold"])] in csv_rows
    payout = next(r for r in csv_rows if r and r[0] == "派息率")
    assert payout[2] == "个股覆盖"
    assert [float(payout[i].rstrip("%")) for i in (1, 3, 4, 5)] == pytest.approx([0, 30, 40, 0])
    document = html.fromstring(report_html(report).decode())
    assert len(document.xpath('//section[h2="逐年计算"]//tbody/tr')) == 20
    assert stock["quote_time"] in document.text_content()
    assert len(document.xpath('//a[starts-with(@href,"https://")]')) == 4

    with ZipFile(BytesIO(reports_zip(snapshot, stocks.iloc[:1]))) as archive:
        assert archive.namelist() == [report.filename + ".html", report.filename + ".csv"]
        assert archive.read(report.filename + ".html") == report_html(report)
        assert archive.read(report.filename + ".csv") == report_csv(report)


def test_report_without_repair_reprices_the_same_cash_flows_and_shows_financing_risk():
    pool, quotes, reports = universe()
    sample = [replace(p, capex=p.net * 2) for p in history(0.25)]
    inputs = estimate(sample, END, DAY, 5, risk())
    cfg = IndependentConfig()
    estimates = {code: inputs for code in quotes}
    snapshot = {"settings": cfg, "time": STAMP.isoformat(), "individual": {},
                "inputs": {"A": (pool, quotes, reports, estimates)}, "scope": "000300"}
    stocks, _, _ = screen_universe("A", pool, quotes, reports, {}, cfg, estimates)
    stock = stocks.iloc[0].to_dict()
    report = build_report(snapshot, stock)
    assert "资金缺口" in stock["flags"]
    data = {s.title: s.tables for s in report.sections}
    assert len(data["逐年计算"][0]) == 15
    assert len(data["逐年经营、资金约束与过渡期"][1]) == 6
    assert not any(s.title.startswith("修复持续性") for s in report.sections)
    assert "不适用" in report_html(report).decode()
    grid = data["资本成本与稳定期回报敏感性"][0]
    assert grid[0]["双门槛"] == pytest.approx(stock["threshold"])
    assert grid[0]["初筛基准"] == pytest.approx(stock["base"])
    assert {0.1, 0.15, 0.2, 0.25}.issubset({r["稳定期 R"].value for r in grid})
    rev = data["现价反推 · 达标所需 EPS 复合增速"][0][0]
    growth = rev["目标所需 EPS 复合增速"].value
    assert stock["start_eps"] * (1 + growth)**5 * rev["固定退出 PE"] / 1.08**5 == pytest.approx(stock["price"])
    assert "环比持平" not in report_html(report).decode()
    comparisons = data["归零对照（每股 CNY）"][0]
    assert [r["筛选价"] for r in comparisons] == [stock[k] for k in BENCHMARKS if pd.notna(stock[k])]
    assert stock["zero_dividend"] == stock["threshold"]
    assert "持有期股息本已为零" in report_html(report).decode()
    assert stock["zero_g"] == stock["both_100"]
    assert stock["both_80"] < stock["both_90"] < stock["both_100"]
    assert stock["both_100"] < data["退出即稳定 · EPS 增长、现金转化率与资本成本"][1][0]["双零门槛"]
    assert all(r["压力价"] is None for r in comparisons[-3:])


def test_zero_transition_uses_existing_funding_limits_and_quote_currency():
    data = estimate(history(0.15), END, DAY, 5, risk())
    cfg = IndependentConfig(overrides={"stress": -0.12, "payout": 0.25}).resolve(data)
    start = data.drivers.start.eps / 0.8
    paths, _ = projected_paths(start, cfg)
    tests = comparison_paths(start, cfg, paths)
    for key in ("base", "conservative", "stress"):
        last = cfg.plans[key][-1]
        eps = last.eps / 0.8
        ratio = min(1, max(0, last.investment / last.eps, 1 - last.available / last.eps))
        factor = 1 + cfg.cost
        first, second = (eps * (1 - ratio - (0.2 - ratio) * i / 3) for i in (1, 2))
        sale = first / factor + (second + eps * 0.8 / cfg.cost) / factor**2
        both = tests["both_80"].paths[key]
        assert both.sale == pytest.approx(sale)
        assert both.eps == paths[key].eps and both.dividends == (0.0,) * cfg.years
        assert tests["zero_g"].paths[key].dividends == paths[key].dividends
        assert tests["zero_dividend"].paths[key].sale == paths[key].sale
        assert paths[key].dividends[-1] == pytest.approx(last.dividend / 0.8)
    assert any(paths["base"].dividends)
    assert cfg.plans["base"][-1].planned == pytest.approx(cfg.plans["base"][-1].eps * 0.25)


def test_page_verified_share_form_only_rebuilds_selected_company_and_preserves_source():
    pool, quotes, reports = universe()
    periods = {c: history() for c in reports}

    def verify(frame, **kwargs):
        frame.loc[0, "核实加权股数"] = 11.0
        frame.loc[0, "来源及页码"] = "测试财报 P6"
        return frame

    with (
        patch("core.valuation_market.fetch_board", return_value=pool),
        patch("core.valuation_market.fetch_quotes", return_value=(quotes, 0)) as prices,
        patch("core.valuation_market.fetch_reports", return_value=reports),
        patch("core.valuation_history.fetch_periods", return_value=periods) as provider,
        patch("core.valuation_screen.risk_inputs", return_value=()),
        patch("core.valuation_screen.fetch_risk", return_value=risk()),
        patch("streamlit.data_editor", side_effect=verify),
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        page.button[0].click().run()
        page.query_params["stock"] = "A:600519"
        page.run()
        next(b for b in page.button if b.label == "更新股本并重算").click().run()
        assert not page.exception and not page.error
        snapshot = page.session_state["valuation_scan"]
        rows = snapshot["stocks"].set_index("code", drop=False)
        assert rows.loc["600519", "start_eps"] == pytest.approx(100 / 11)
        assert rows.loc["600900", "start_eps"] == 10
        assert prices.call_count == provider.call_count == 1
        assert "测试财报 P6" in report_html(build_report(snapshot, rows.loc["600519"].to_dict())).decode()


def test_stable_capital_ignores_rounded_eps_and_rebuilds_crrc_ttm():
    common = {"SECURITY_CODE": "601766", "CURRENCY": "CNY", "TOTAL_SHARE": 999}
    rows = [
        {**common, "REPORT_DATE": "2025-09-30", "NOTICE_DATE": "2025-10-30", "TOTALOPERATEREVE": 183_873_669_000,
         "PARENTNETPROFIT": 99e8, "KCFJCXSYJLR": 90_954_740_000 / 10, "EPSKCJB": 0.32},
        {**common, "REPORT_DATE": "2025-12-31", "NOTICE_DATE": "2026-03-28", "TOTALOPERATEREVE": 273_065_415_000,
         "PARENTNETPROFIT": 132e8, "KCFJCXSYJLR": 10_975_000_000, "EPSKCJB": 0.38},
        {**common, "REPORT_DATE": "2026-03-31", "NOTICE_DATE": "2026-04-30", "TOTALOPERATEREVE": 40e9,
         "PARENTNETPROFIT": 1e9, "KCFJCXSYJLR": 439_500_000, "EPSKCJB": 0.02},
        {**common, "REPORT_DATE": "2026-09-30", "NOTICE_DATE": "2026-10-31", "TOTALOPERATEREVE": 194_685_277_000,
         "PARENTNETPROFIT": 10_313_856_000, "KCFJCXSYJLR": 9_368_686_000, "EPSKCJB": 0.33},
    ]
    shares = 28_698_864_088
    capital = [{**common, "END_DATE": "2020-01-17", "NOTICE_DATE": "2020-01-10", "CHANGE_REASON": "限售股份上市",
                "TOTAL_SHARES": shares, "TOTAL_SHARES_CHANGE": 0}]
    periods = parse_a_history(rows, [], [], [], DAY, capital)["601766"]
    assert [p.shares for p in periods] == [shares] * 4
    assert periods[2].implied_shares == 21_975_000_000
    assert periods[2].share_gap == pytest.approx(21_975_000_000 / shares - 1)
    assert estimate(periods, END, DAY, 5).rolling[-1].eps == pytest.approx(11_248_212_000 / shares)


def test_capital_uses_effective_days_and_does_not_average_conflicts_or_snapshots():
    code = "600900"
    row = {"SECURITY_CODE": code, "REPORT_DATE": "2026-06-30", "NOTICE_DATE": "2026-08-24", "CURRENCY": "CNY",
           "PARENTNETPROFIT": 90, "KCFJCXSYJLR": 80, "EPSKCJB": 0.8}
    anchor = {"SECURITY_CODE": code, "END_DATE": "2025-12-31", "NOTICE_DATE": "2026-01-31", "TOTAL_SHARES": 100,
              "CHANGE_REASON": "股份性质变更", "TOTAL_SHARES_CHANGE": 0}
    issuance = {**anchor, "END_DATE": "2026-04-01", "NOTICE_DATE": "2026-04-05", "TOTAL_SHARES": 120,
                "TOTAL_SHARES_CHANGE": 20, "CHANGE_REASON": "增发上市"}

    def parse(*events):
        return parse_a_history([row], [], [], [], DAY, [anchor, *events])[code][0]

    weighted = parse(issuance)
    assert weighted.shares == pytest.approx((90 * 100 + 91 * 120) / 181)
    assert parse(issuance, {**issuance, "NOTICE_DATE": "2027-01-01", "TOTAL_SHARES": 200}).shares == weighted.shares
    conflict = parse(issuance, {**issuance, "TOTAL_SHARES": 125})
    assert conflict.capital_shares is None and conflict.shares == 100 and "冲突" in conflict.share_basis
    snapshot = parse({**issuance, "END_DATE": "2026-06-30", "NOTICE_DATE": "2026-08-24", "CHANGE_REASON": "期权行权"})
    assert snapshot.capital_shares is None and "生效日不明" in snapshot.share_basis
    treasury = parse({**issuance, "TOTAL_SHARES": 100, "TOTAL_SHARES_CHANGE": 0, "CHANGE_REASON": "股份回购"})
    assert treasury.capital_shares is None and "库存股" in treasury.share_basis


def fiscal_history():
    q2, q3 = date(2025, 6, 30), date(2025, 9, 30)
    rows = [replace(p, recurring=59, revenue=550) if p.end == q2 else
            replace(p, recurring=88, revenue=780) if p.end == q3 else p for p in history()]
    return rows + [
        Period(date(2026, 6, 30), date(2026, 8, 25), 2, 600, 70, 70, 7, operating=100, capex=8),
        Period(date(2026, 9, 30), date(2026, 10, 25), 3, 830, 92, 92, 9.2, operating=140, capex=11),
    ]


def test_fiscal_candidates_keep_distinct_scenario_starts_and_zero_growth_anchors():
    data = estimate(fiscal_history(), END, DAY, 5, risk())
    result = data.drivers.outlook
    seasonal, unchanged, continued, weaker = result.forecasts
    assert seasonal.profit > continued.profit > unchanged.profit > weaker.profit
    assert result.paths["base"] == continued and result.paths["conservative"] == unchanged
    assert result.paths["stress"] == weaker
    assert result.ttm.eps == pytest.approx(10.4)
    assert result.normal.eps == pytest.approx(result.ttm.eps)
    assert result.flat_profit == 114 and "100%" in result.flags[0]

    cfg = IndependentConfig().resolve(data)
    start = continued.eps / 0.8
    priced, _ = projected_paths(start, cfg, fx=0.8)
    compared = comparison_paths(start, cfg, priced, fx=0.8)
    assert [priced[k].eps[0] for k in ("base", "conservative", "stress")] == pytest.approx(
        [result.paths[k].eps * (1 + cfg.plans[k][0].growth) / 0.8 for k in ("base", "conservative", "stress")])
    for key, point in (("flat", result.ttm), ("flat_normal", result.normal), ("flat_forecast", continued)):
        for conversion in (1.0, 0.9, 0.8):
            assert compared[f"{key}_{conversion * 100:.0f}"].limit == pytest.approx(
                point.eps / 0.8 * conversion / cfg.cost / (1 + cfg.target)**cfg.years)
    confirmed = data.verify_start(FiscalEvidence(250, 22, "交付凭据"), END, DAY)
    assert confirmed.risk is data.risk and confirmed.rolling == data.rolling
    assert confirmed.drivers.start.profit == 114 and "交付凭据" in confirmed.drivers.start.basis
    assert confirmed.drivers.outlook.paths["conservative"] == unchanged
    assert confirmed.verify_start(None, END, DAY).drivers.outlook == result
    with pytest.raises(ValueError, match="经营预测的依据"):
        FiscalEvidence(250, 22, "")


def test_cash_scope_and_working_capital_are_reconciled_once_and_missing_parts_are_not_zeroed():
    source = [replace(p, operating=p.net * 1.2, consolidated_profit=p.net * 1.5, minority_profit=p.net * 0.5,
                      working_capital=p.net * 0.4, financial_cash=(("deposits", p.net * 0.3), ("loans", -p.net * 0.1)))
              for p in history()]
    data = estimate(source, END, DAY, 5, risk())
    current = data.coverage[-1]
    assert current.operating == 120 and current.consolidated_profit == 150
    assert current.minority_profit == 50 and current.financial_net == 20 and current.adjusted_operating == 100
    cfg = IndependentConfig().resolve(data, {"base": 0})
    ordinary = cfg.plans["base"][0]
    assert data.drivers.current_conversion == pytest.approx(100 / 150)
    assert ordinary.working_capital == pytest.approx(4)
    assert ordinary.operating == pytest.approx(ordinary.eps * (140 / 150) - ordinary.working_capital)
    joint = cfg.joint_plan[0]
    assert joint.working_capital == pytest.approx(joint.sales * 0.04 * 1.2)
    assert joint.capex >= cfg.plans["stress"][0].capex
    assert joint.dividend <= cfg.plans["stress"][0].dividend / 2

    unverified = replace(source[-1], financial_cash=(("deposits", 30), ("loans", None)), working_capital=None)
    missing = estimate([*source[:-1], unverified], END, DAY, 5, risk())
    assert missing.coverage[-1].financial_net is None
    assert missing.coverage[-1].adjusted_operating == 120 and missing.drivers.working is None
    assert missing.drivers.current_conversion == pytest.approx(120 / 150)


def test_retention_updates_the_next_year_capacity_without_crediting_unused_equity_at_exit():
    sample = [replace(p, dps=0.15) for p in history(0.35, payout=0.6)]
    data = estimate(sample, END, DAY, 5, risk())
    cfg = IndependentConfig().resolve(data)
    first, second, *_ = cfg.plans["base"]
    assert first.dividend < first.planned
    assert first.retained == pytest.approx(first.eps - first.dividend)
    assert first.unused_retained == pytest.approx(first.retained - first.investment)
    demand = data.drivers.demand["base"] * 0.8 + 0.01 * 0.2
    assert second.sales / first.sales - 1 == pytest.approx(
        min(demand, first.retained / first.sales / data.drivers.intensity))
    paths, terminals = projected_paths(data.drivers.start.eps, cfg)
    assert paths["base"].sale == terminals["base"].value


@pytest.mark.parametrize("override", [{}, {"new_return": 0.13}])
def test_critical_capital_cost_and_required_r_reprice_the_full_transition(override):
    data = estimate(fiscal_history(), END, DAY, 5, risk())
    cfg = IndependentConfig(overrides={"cost": 0.0453582, **override}).resolve(data)
    paths, terminals = projected_paths(data.drivers.start.eps, cfg)
    threshold = dual_limit(paths, cfg)
    k, _ = critical_cost(threshold, cfg, paths)
    assert k == pytest.approx(cfg.cost)
    assert dual_limit(reprice(cfg, paths, k + 0.00001, return_at_cost(cfg, k + 0.00001)), cfg) < threshold
    for key, plan in cfg.plans.items():
        path = paths[key]
        sale = projected_terminal(path.eps[-1], cfg.cost, 0.094, plan).value
        need, status = linked_return_for_sale(path.eps[-1], sale, cfg.cost, plan)
        assert need == pytest.approx(0.094) and status == "过渡与终值同步重算"
        assert projected_terminal(path.eps[-1], cfg.cost, need, plan).value == pytest.approx(sale)
        assert linked_return_for_sale(path.eps[-1], terminals[key].value, cfg.cost, plan)[0] == pytest.approx(cfg.new_return)


def test_pe_source_filters_mismatched_dates_codes_and_duplicates():
    new = {"SECURITY_CODE": "601766", "TRADE_DATE": "2026-12-29", "PE_TTM": 14.83}
    old = {**new, "TRADE_DATE": "2026-11-27", "PE_TTM": 14.1}
    conflict = {**new, "TRADE_DATE": "2026-10-30"}
    with patch("core.valuation_history._em_pages", return_value=[
        old, new, old, conflict, {**conflict, "PE_TTM": 20}, {**new, "TRADE_DATE": "2026-12-28"},
        {**new, "TRADE_DATE": "2026-12-30"}, {**new, "SECURITY_CODE": "601767"},
    ]) as api:
        assert _market_pe(("601766",), DAY) == {"601766": ((date(2026, 11, 27), 14.1), (DAY, 14.83))}
        assert "(TRADE_DATE in ('" in api.call_args.args[1]["filter"]


def test_fragile_gate_joint_stress_and_pe_checks_share_snapshot_in_exports():
    pool, quotes, reports = universe()
    market_pe = tuple((DAY - timedelta(days=30 * (i + 1)), 10 + i) for i in range(12))
    history_source = FinancialHistory(tuple(fiscal_history()), (*market_pe, (DAY, 88)))
    inputs = estimate(history_source, END, DAY, 5, risk())
    base_settings = IndependentConfig(overrides={"cost": 0.0453582})
    cfg = base_settings.resolve(inputs)
    paths, _ = projected_paths(inputs.drivers.start.eps, cfg)
    adverse = cfg.cost + 0.005
    higher_limit = dual_limit(reprice(cfg, paths, adverse, adverse), cfg)
    regular_limit = dual_limit(paths, cfg)
    quotes["600519"] = replace(quotes["600519"], price=(higher_limit + regular_limit) / 2)
    estimates = dict.fromkeys(quotes, inputs)
    stocks, skipped, _ = screen_universe("A", pool, quotes, reports, {}, base_settings, estimates)
    assert skipped.empty
    stock = stocks.iloc[0].to_dict()
    assert stock["regular_passed"] and stock["status"] == "临界通过，需人工复核"
    assert "k 上调 0.5 个百分点后未通过" in stock["flags"]
    assert stock["higher_k_threshold"] == higher_limit
    stressed, stress_terminal = joint_stress(cfg, stock["start_eps"], stock["fx"])
    assert stress_terminal.cost == 0.08 and stress_terminal.return_on_new_equity == cfg.new_return
    assert stock["joint_total"] == pytest.approx(stressed.returns(stock["price"])["total"])
    assert stressed.value(cfg.target) < paths["stress"].value(cfg.target)
    assert "600519" not in filter_matches(stocks, 0, True, benchmark="both_100").code.tolist()
    snapshot = {"settings": base_settings, "time": STAMP.isoformat(), "individual": {}, "benchmark": "both_100",
                "inputs": {"A": (pool, quotes, reports, estimates)}, "scope": "000300"}
    report = build_report(snapshot, stock)
    data = {section.title: section.tables for section in report.sections}
    assert data["筛选状态与临界资本成本"][0][0]["判断"] == "通过"
    assert data["筛选状态与临界资本成本"][0][1]["判断"] == "未通过"
    fixed = data["固定退出 PE 对照 A 与历史分位"][0]
    assert [r["固定退出 PE"] for r in fixed[-3:]] == pytest.approx([12.75, 15.5, 18.25])
    joint = data["联合压力 · 经营、现金与风险溢价"][0][-1]
    assert joint["报价累计损益"].value == pytest.approx(stock["joint_total"])
    for content in (report_html(report).decode(), report_csv(report).decode("utf-8-sig")):
        assert "临界通过，需人工复核" in content and "历史市场 PE P50" in content
        assert all(BENCHMARKS[key] in content for key in ("flat_100", "flat_normal_100", "flat_forecast_100"))
    with ZipFile(BytesIO(reports_zip(snapshot, stocks.iloc[:1]))) as archive:
        assert archive.read(report.filename + ".csv") == report_csv(report)


def test_fiscal_evidence_form_recalculates_selected_stock_on_the_same_snapshot():
    pool, quotes, reports = universe()
    with (
        patch("core.valuation_market.fetch_board", return_value=pool),
        patch("core.valuation_market.fetch_quotes", return_value=(quotes, 0)) as quote_provider,
        patch("core.valuation_market.fetch_reports", return_value=reports),
        patch("core.valuation_history.fetch_periods", return_value=dict.fromkeys(reports, fiscal_history())) as provider,
        patch("core.valuation_screen.risk_inputs", return_value=()),
        patch("core.valuation_screen.fetch_risk", return_value=risk()) as risk_provider,
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        page.button[0].click().run()
        initial = page.session_state["valuation_scan"]["stocks"].set_index("code")
        page.query_params["stock"] = "A:600519"
        page.run()
        next(w for w in page.number_input if w.label.startswith("剩余期间营收")).set_value(270.0)
        next(w for w in page.number_input if w.label.startswith("剩余期间估值利润")).set_value(23.0)
        next(w for w in page.text_input if w.label.startswith("订单")).set_value("交付记录")
        next(b for b in page.button if b.label == "采用预测并重算").click().run()
        assert not page.exception and not page.error
        saved = page.session_state["valuation_scan"]
        updated = saved["stocks"].set_index("code", drop=False)
        assert updated.loc["600519", "start_eps"] == pytest.approx(11.5)
        assert updated.loc["600519", "flat_100"] == initial.loc["600519", "flat_100"]
        assert updated.loc["600900", "threshold"] == initial.loc["600900", "threshold"]
        assert "交付记录" in report_html(build_report(saved, updated.loc["600519"].to_dict())).decode()
        next(b for b in page.button if b.label == "恢复自动补全").click().run()
        assert not page.exception
        assert page.session_state["valuation_scan"]["stocks"].iloc[0].threshold == initial.loc["600519", "threshold"]
        assert provider.call_count == quote_provider.call_count == 1 and risk_provider.call_count == 2


def test_missing_weighted_shares_preserves_independent_rolling_totals():
    rows = history()
    rows[-5] = replace(rows[-5], share_factor=None)
    result = estimate(rows, END, DAY, 5)
    prior, current = result.rolling[-5], result.rolling[-1]
    assert prior.eps is None and prior.margin == pytest.approx(.1)
    assert current.sales_growth == pytest.approx(.08)
    assert current.profit_growth == pytest.approx(.08)
    assert current.unit_sales_growth is None and current.growth is None
    assert "股数" in current.excluded
    assert sum(p.sales_growth is not None for p in result.rolling) == 20


def test_missing_profit_does_not_erase_sales_per_share():
    rows = history()
    rows[-5] = replace(rows[-5], recurring=None, verified_shares=10)
    current = estimate(rows, END, DAY, 5).rolling[-1]
    assert current.unit_sales_growth == pytest.approx(.08)
    assert current.sales_growth == pytest.approx(.08)
    assert current.growth is current.profit_growth is None


def test_multiperiod_screen_uses_three_windows_and_preserves_manual_return():
    from core.valuation_screen import ScreenConfig, window_checks
    config = ScreenConfig(new_return=.15)
    paths, _ = projected_paths(5, config)
    pairs = tuple((DAY - timedelta(weeks=i + 1), DAY - timedelta(weeks=i),
                   (.02 if i < 52 else .005) * (-1)**i, .01 * (-1)**i) for i in reversed(range(152)))
    sample = replace(risk(), returns=pairs)
    checks = window_checks(config, paths, sample)
    worst = reprice(config, paths, .14, .15)
    assert checks["cost_stability"] == "高度敏感"
    assert checks["robust"] == pytest.approx(dual_limit(worst, config))
    assert checks["robust_target"] == pytest.approx(min(worst[k].value(.08) for k in ("base", "conservative")))
    for insufficient in (None, risk(), replace(sample, returns=pairs[-104:]), replace(sample, returns=pairs[-105:])):
        assert pd.isna(window_checks(config, paths, insufficient)["robust"])


def test_deye_exported_cashflows_at_uniform_target():
    from core.stock_valuation import Path as CashPath
    from core.valuation_comparison import uniform_limit
    from core.valuation_screen import ScreenConfig
    dividends = tuple(2.077142857 * 1.01**i for i in range(1, 6))
    conservative = CashPath((3.949179, 4, 4.1, 4.3, 4.456647), dividends, 71.606621)
    paths = {"base": replace(conservative, sale=135.73), "conservative": conservative}
    assert dual_limit(paths, ScreenConfig()) == pytest.approx(62.513894, abs=.00001)
    assert uniform_limit(paths, ScreenConfig()) == pytest.approx(57.266786, abs=.00001)


def test_dividend_growth_cap_survives_manual_share_verification():
    rows = history()
    rows[-1] = replace(rows[-1], dps=.1)
    inputs = estimate(rows, END, DAY, 5, dividend_growth_cap=.05)
    verified = inputs.verify_shares({}, END, DAY)
    assert verified.resolve({})[1]["base"][-1].dividend == pytest.approx(.1 * 1.05**5)


def test_deye_margin_study_rebuilds_dividends_terminal_and_hurdles():
    from core.valuation_forecast import Drivers, Start
    from core.valuation_margin import MarginStudy
    from core.valuation_screen import ScreenConfig
    from types import SimpleNamespace

    # 2026-12-31 export: recover the endpoint capex intensities from years 1 and 5.
    shares = 1_271_486_380.684524
    start = Start(2026, 20_557_173_743.02, 4_748_297_408.05, shares, "同比持平")
    first_sales = 21_871_658_812.272491
    last_sales = 25_283_161_332.549683
    first_capex = 1.260699 * shares / first_sales
    normal_capex = (1.966308 * shares / last_sales - .2 * first_capex) / .8
    drivers = Drivers(SimpleNamespace(paths={"conservative": start}),
                      {"conservative": first_sales / start.revenue - 1},
                      {"conservative": 5_783_815_145.703355 / last_sales}, .621275,
                      1, normal_capex, 1, first_capex, .8726, 2.077142857)
    config = ScreenConfig(payout=.6909, cost=.06213078, new_return=.06213078)
    study = MarginStudy(drivers, config, 1)
    margin = drivers.margins["conservative"]
    original = study.rerun(margin)
    assert original.value(.06) == pytest.approx(63.399712, abs=.00001)
    aligned = study.rerun(.2239727923)
    assert aligned.value(.06) == pytest.approx(62.23228, abs=.0001)
    assert aligned.value(.08) == pytest.approx(57.0103, abs=.0001)
    assert aligned.exit_pe < original.exit_pe
    assert sum(study.rerun(margin - .05).dividends) < sum(original.dividends)
    floor, target = study.boundaries(62.31)
    assert floor[2] == pytest.approx(.22429158)
    assert floor[3] == pytest.approx(4.4599772)
    assert target[2] is None and "上限" in target[-1]
    recovery = list(study.boundaries(62.39, recovery=True))[1]
    assert .24 < recovery[2] < .26
    assert study.rerun(recovery[2]).value(.08) == pytest.approx(62.39)
    from core.valuation_sensitivity import price_plan, cash_differences
    assert price_plan(study.plan(.2239727923), replace(config, return_linked=True), 1,
                      .1023500041).value(.08) == pytest.approx(37.5153, abs=.0001)
    assert list(cash_differences(study.plan(margin)))[-1][1] == pytest.approx(2.684907, abs=.00001)


def test_manual_payout_does_not_disable_dividend_cap():
    rows = history()
    rows[-1] = replace(rows[-1], dps=.1)
    limited = estimate(rows, END, DAY, 5)
    unrestricted = estimate(rows, END, DAY, 5, dividend_growth_cap=None)
    assert limited.resolve({"payout": .3})[1]["base"][0].dividend == pytest.approx(.101)
    assert unrestricted.resolve({"payout": .3})[1]["base"][0].dividend > .101


def test_margin_screen_ignores_manual_eps_and_reports_historical_losses():
    from core.valuation_margin import latest_margin
    pool, quotes, reports = universe()
    rows = history()
    assert latest_margin(rows) == pytest.approx(.1)
    assert latest_margin(rows[:-2] + rows[-1:]) is None
    rows[-9] = replace(rows[-9], recurring=-100, verified_shares=10)
    inputs = estimate(rows, END, DAY, 5, risk())
    estimates = {code: inputs for code in reports}
    config = IndependentConfig(overrides={"conservative": .01})
    stocks, _, _ = screen_universe("A", pool, quotes, reports, {}, config, estimates, {})
    assert len(stocks) == 2 and stocks.margin_cap.isna().all()
    assert stocks["flags"].str.contains("滚动亏损").all()
    assert filter_matches(stocks, .05, True, benchmark="margin_cap").empty


def test_cash_differences_do_not_fill_missing_years():
    from types import SimpleNamespace
    from core.valuation_sensitivity import cash_differences
    plan = [SimpleNamespace(available=v, dividend=1) for v in (4, -4, None, 3)]
    assert list(cash_differences(plan)) == [(3, 3, 0), (-5, -2, 2), (None, None, None), (2, None, None)]


def test_v7_snapshot_forward_validation_and_three_way_threshold(tmp_path):
    from core.valuation_snapshot import save_snapshot, read_snapshot
    from validate_valuation import evaluate
    pool, quotes, reports = universe()
    del quotes['600900']
    pairs = tuple((DAY - timedelta(weeks=i + 1), DAY - timedelta(weeks=i),
                   (.02 if i < 52 else .005) * (-1)**i, .01 * (-1)**i) for i in reversed(range(152)))
    inputs = estimate(history(), END, DAY, 5, replace(risk(), returns=pairs))
    settings = IndependentConfig()
    estimates = {'600519': inputs}
    stocks, skipped, _ = screen_universe('A', pool, quotes, reports, {}, settings, estimates, {})
    assert stocks.iloc[0].margin_robust_target == pytest.approx(stocks.iloc[0].robust_target)
    assert stocks.iloc[0].margin_robust_target > 0
    scan = dict(settings=settings, model=7, time=STAMP.isoformat(), markets=['A'], scope='000300',
                stocks=stocks, skipped=skipped, inputs={'A': (pool, quotes, reports, estimates)},
                fx={}, warnings=[], stats=pd.DataFrame(), individual={})
    path = save_snapshot(scan)
    assert save_snapshot(scan) != path
    header, first, second = read_snapshot(path)
    assert second['skip'] and first['result']['margin_robust_target'] > 0
    cutoff = datetime.fromisoformat(header['created']).date()
    announced = max(cutoff + timedelta(days=10), date(2027, 4, 30))
    actual = dict(market='A', code='600519', currency='CNY', year='2026', announced=announced.isoformat(),
                  revenue=1000, profit=80, eps=8)
    frame, count = evaluate(path, [actual], announced - timedelta(days=1))
    assert count == 1 and not frame.matched.any()
    frame, _ = evaluate(path, [actual], announced)
    assert frame.loc[frame.matched, 'horizon'].eq(1).all()
    assert frame[frame.matched].iloc[0].eps_error == pytest.approx(first['plans']['base'][0]['eps'] - 8)


def test_reversed_revenue_quarantines_all_prices_and_forecasts(tmp_path):
    from core.valuation_snapshot import save_snapshot
    from validate_valuation import evaluate
    pool, quotes, reports = universe()
    rows = history()
    rows[-2] = replace(rows[-2], revenue=1100)
    suspect = estimate(rows, END, DAY, 5, risk())
    assert any('累计营收低于' in b for b in suspect.blockers)
    inputs = {'600519': suspect, '600900': estimate(history(), END, DAY, 5, risk())}
    cfg = IndependentConfig()
    quotes = {k: replace(q, price=1) for k, q in quotes.items()}
    stocks, skipped, _ = screen_universe('A', pool, quotes, reports, {}, cfg, inputs)
    bad = stocks.iloc[0].to_dict()
    assert bad['regular_passed'] and not bad['effective_passed']
    assert filter_matches(stocks, .1, True, benchmark='fixed_k_8').code.tolist() == ['600900']
    snapshot = dict(settings=cfg, time=STAMP.isoformat(), individual={}, markets=['A'], model=8,
                    inputs={'A': (pool, quotes, reports, inputs)}, scope='000300', fx={}, warnings=[],
                    stats=pd.DataFrame(), stocks=stocks, skipped=skipped)
    report = build_report(snapshot, bad)
    for body in (report_html(report), report_csv(report)):
        assert '隔离试算' in body.decode('utf8') and '累计营收低于' in body.decode('utf8')
    frame, skipped = evaluate(save_snapshot(snapshot), [], date(2099, 1, 1))
    assert skipped == 1 and set(frame.code) == {'600900'}


def test_share_conflict_needs_documented_verification():
    rows = history()
    rows[-1] = replace(rows[-1], capital_shares=8)
    inputs = estimate(rows, END, DAY, 5)
    assert any('股数偏差' in b for b in inputs.blockers)
    checked = inputs.verify_shares({END: (8, '年报加权股数附注')}, END, DAY)
    assert not checked.blockers and any('人工股数依据' in v for v in checked.quality_notes)


def test_diantou_earnings_pe_and_dividend_bridge():
    from core.stock_valuation import Path as CashPath
    from core.valuation_comparison import return_bridge
    price = 27.13
    path = CashPath((2.6, 2.4, 2.2, 1.9, 1.778585), (.7828, .5112, .003531, 0., 0.), 34.782638)
    parts = return_bridge(price, 3.03182, path, .06)
    assert parts['pe_change'] == pytest.approx(1.18545, abs=.0001)
    assert not parts['no_expansion_pass'] and parts['no_expansion_irr'] == pytest.approx(-.091, abs=.0001)
    assert sum(v for k, v in parts.items() if k.endswith('_contribution')) == pytest.approx(path.returns(price)['total'])
