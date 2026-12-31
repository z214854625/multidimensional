from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd
import pytest
import requests

from core.stock_valuation import five_prices, present_value
from core.valuation_audit import comparison_sections
from core.valuation_comparison import BENCHMARKS, benchmark_labels, comparison_paths, zero_growth_sale
from core.valuation_market import Fx, Listing, Quote, Report, Universe, fetch_index, parse_index, parse_quotes, parse_reports
from core.valuation_screen import ScreenConfig, filter_matches, projected_paths, screen_universe


DAY = date(2026, 12, 29)
QUOTE_TIME = datetime(2026, 12, 29, 15, tzinfo=timezone(timedelta(hours=8)))


def test_index_timeout_retries_once_and_never_returns_stale_data(tmp_path, monkeypatch):
    monkeypatch.setattr("core.valuation_market._INDEX_CACHE", tmp_path)
    with patch("core.valuation_market._get", side_effect=requests.ReadTimeout) as request:
        with pytest.raises(requests.ReadTimeout):
            fetch_index("000300", DAY)
        assert request.call_count == 2


def test_index_must_match_official_snapshot_code_count_and_date():
    count = 50
    frame = pd.DataFrame({
        "日期Date": ["20261229"] * count, "指数代码 Index Code": ["000016"] * count,
        "成份券代码Constituent Code": [600000 + i for i in range(count)],
        "成份券名称Constituent Name": ["Sample"] * count,
    })
    pool = parse_index(frame, "000016", DAY)
    assert pool.as_of == DAY
    assert pool.members[0].symbol == "sh600000"
    with pytest.raises(ValueError, match="数量"):
        parse_index(frame.iloc[:-1], "000016", DAY)
    with pytest.raises(ValueError, match="日期"):
        parse_index(frame, "000016", DAY + timedelta(days=11))
    with pytest.raises(ValueError, match="重复"):
        parse_index(pd.concat([frame.iloc[:-1], frame.iloc[[0]]]), "000016", DAY)


def _raw_quote(symbol, code, stamp, currency, price="9.88", volume="100"):
    cells = [""] * 77
    cells[1], cells[2], cells[3], cells[6], cells[30], cells[75] = "Sample", code, price, volume, stamp, currency
    return f'v_{symbol}="' + "~".join(cells) + '";'


def test_market_quotes_require_identity_real_volume_time_and_currency():
    listing = Listing("80700", "HK dual", "hk80700", "00700")
    now = QUOTE_TIME + timedelta(hours=3)
    raw = _raw_quote("hk80700", "80700", "2026/12/29 16:01:11", "CNY")
    quote = parse_quotes(raw, "HK", [listing], now)["80700"]
    assert quote.price == 9.88 and quote.currency == "CNY"
    assert quote.time.isoformat() == "2026-12-29T16:01:11+08:00"
    for raw in [
        _raw_quote("hk80700", "00700", "2026/12/29 16:01:11", "CNY"),
        _raw_quote("hk80700", "80700", "2026/12/07 16:01:11", "CNY"),
        _raw_quote("hk80700", "80700", "2026/12/30 16:01:11", "CNY"),
        _raw_quote("hk80700", "80700", "2026/12/29 16:01:11", "", volume="0"),
    ]:
        assert not parse_quotes(raw, "HK", [listing], now)
    us = Listing("BRK.B", "Sample B", "usBRK.B", "BRK.B")
    assert parse_quotes(_raw_quote("usBRK.B", "BRK.B.N", "2026-12-28 16:00:00", ""), "US", [us], now)["BRK.B"].currency == "USD"
    assert not parse_quotes(_raw_quote("usBRK.B", "BRK.A.N", "2026-12-28 16:00:00", ""), "US", [us], now)


def test_report_does_not_use_future_announcement_or_treat_loss_as_missing():
    raw = {"SECURITY_CODE": "600519", "REPORTDATE": "2025-12-31", "NOTICE_DATE": "2026-04-01",
           "BASIC_EPS": 10, "DEDUCT_BASIC_EPS": -1.5, "BOARD_NAME": "白酒"}
    report = parse_reports("A", [raw, {**raw, "NOTICE_DATE": "2027-01-01", "DEDUCT_BASIC_EPS": 20}], DAY)["600519"]
    assert (report.eps, report.basis, report.currency, report.financial) == (-1.5, "年报扣非基本 EPS", "CNY", False)
    hk = {"SECURITY_CODE": "00700", "REPORT_DATE": "2025-12-31", "CURRENCY_CODE": "CNY", "ORG_TYPE": "004"}
    report = parse_reports("HK", [{**hk, "STD_ITEM_CODE": "004027002", "AMOUNT": 20},
                                  {**hk, "STD_ITEM_CODE": "004027003", "AMOUNT": 18}], DAY)["00700"]
    assert (report.eps, report.basis, report.currency, report.announced) == (18, "年报摊薄 EPS", "CNY", None)


def test_screen_matches_relative_bounds_and_audit_reproduces_each_price():
    cfg = ScreenConfig()
    eps_in_hkd = 10 / 0.85
    paths, stable = projected_paths(eps_in_hkd, cfg)
    assert stable["base"].earnings == pytest.approx(paths["base"].eps[-1] * 1.01)
    threshold = five_prices(paths, cfg.target, cfg.floor)["dual"]
    codes = ("00001", "00002", "00003", "00004", "00005", "00006", "00007", "00008")
    universe = Universe(tuple(Listing(code, code, "hk" + code, code) for code in codes), "test")
    quote = Quote(threshold, QUOTE_TIME, "HKD")
    quotes = {code: replace(quote, price=threshold * multiplier)
              for code, multiplier in zip(codes, (0.95, 1.05, 0.7, 1.06, 1, 1, 1, 1))}
    quotes["00005"] = replace(quote, time=QUOTE_TIME - timedelta(days=1))
    quotes["00008"] = replace(quote, currency="EUR")
    report = Report(10, "CNY", date(2025, 12, 31), None, "年报摊薄 EPS", "004", False)
    reports = dict.fromkeys(codes, report)
    reports["00006"] = replace(report, eps=0)
    reports["00007"] = replace(report, financial=True)
    rows, skipped, session = screen_universe("HK", universe, quotes, reports, {"HKD": Fx(0.85, QUOTE_TIME)}, cfg)
    assert session == DAY
    assert sorted(filter_matches(rows, 0.05).code) == ["00001", "00002"]
    assert filter_matches(rows, 0, at_or_below=True).code.tolist() == ["00001", "00003"]
    assert len(skipped) == 4
    saved = rows.set_index("code").loc["00001"]
    reconstructed, _ = projected_paths(saved.start_eps, cfg)
    assert saved.threshold == five_prices(reconstructed, cfg.target, cfg.floor)["dual"]
    assert saved.report_eps == 10
    assert saved.fx == 0.85
    assert saved.flat_80 == pytest.approx(eps_in_hkd * 0.8 / cfg.cost / (1 + cfg.target) ** cfg.years)
    assert filter_matches(rows, 0.05, benchmark="flat_80").empty
    assert filter_matches(rows, 0.05, benchmark="flat_90").code.tolist() == ["00003"]
    assert filter_matches(rows, 0, True, benchmark="both_100").code.tolist() == ["00003"]


def test_zero_comparisons_reproduce_the_original_002463_fixed_paths():
    # Recover unrounded growth from the displayed terminal EPS in the old report.
    start = 3.407973
    growth = tuple((last / start) ** 0.2 - 1 for last in (13.057728, 13.057728, 5.988830, 2.047146))
    cfg = ScreenConfig(growth=growth, payout=0.3335110902, cost=0.0876260466, new_return=0.5425479784)
    paths, terminals = projected_paths(start, cfg)
    tests = comparison_paths(start, cfg, paths)
    assert list(tests) == list(benchmark_labels(False))
    for key, expected in {
        "threshold": (123.97, 63.87, 21.22),
        "zero_g": (111.89, 57.78, 19.33),
        "zero_dividend": (113.50, 57.15, 17.79),
        "both_100": (101.42, 51.07, 15.90),
    }.items():
        result = tests[key]
        actual = result.base_price, result.limit, result.paths["stress"].value(cfg.target)
        assert tuple(round(v, 2) for v in actual) == expected
    assert round(tests["flat_100"].limit, 2) == 26.47
    assert round(tests["flat_100"].floor_price, 2) == 29.06
    assert round(tests["flat_80"].limit, 2) == 21.18
    assert round(tests["flat_100"].paths["base"].sale, 2) == 38.89
    assert tests["both_100"].paths["stress"].eps == paths["stress"].eps
    assert tests["both_100"].paths["stress"].eps[-1] < start

    stock = {"price": 66.29, "start_eps": start, "currency": "CNY"}
    _, detail, sensitivity = comparison_sections(stock, cfg, paths, terminals)
    both = next(r for r in detail.tables[0] if r["估值对照"] == BENCHMARKS["both_100"])
    assert both["稳定期 R"] == "不适用" and both["增长再投资率"].value == 0
    assert both["股息现值"] == 0 and both["过渡期 FCFE 1"] is None
    growth_grid, risk_grid = sensitivity.tables
    assert [r["EPS 恒定年增"].value for r in growth_grid] == [-0.10, -0.05, 0, 0.03, 0.05, 0.10, 0.15, 0.2, 0.25]
    assert growth_grid[2]["λ 80%"] == pytest.approx(tests["flat_80"].limit)
    assert len(risk_grid) == 9 and round(risk_grid[0]["目标所需 EPS 复合增速"].value * 100, 2) == 20.15
    for row in risk_grid:
        for key, rate in (("目标所需 EPS 复合增速", cfg.target), ("底线所需 EPS 复合增速", cfg.floor)):
            assert start * row["退出 PE"] * ((1 + row[key].value) / (1 + rate)) ** cfg.years == pytest.approx(66.29)


def test_zero_growth_never_uses_R_and_flat_reference_is_target_only():
    config = ScreenConfig(years=2, floor=0.12)
    paths, _ = projected_paths(5, config)
    other = replace(config, new_return=0.16)
    original = comparison_paths(5, config, paths)
    changed = comparison_paths(5, other, projected_paths(5, other)[0])
    for key in benchmark_labels(False):
        if key in ("threshold", "zero_dividend"):
            assert original[key].limit != changed[key].limit
        else:
            assert original[key] == changed[key]
    assert original["flat_90"].paths["base"].eps == (5, 5)
    assert original["flat_90"].limit > original["flat_90"].floor_price
    assert original["flat_90"].limit == pytest.approx(5 * 0.90 / config.cost / 1.08**2)
    for key in ("base", "conservative", "stress"):
        regular = paths[key]
        no_dividend = original["zero_dividend"].paths[key]
        assert regular.sale == no_dividend.sale and regular.eps == no_dividend.eps
        assert original["zero_g"].paths[key].dividends == regular.dividends
        assert regular.value(0.08) - no_dividend.value(0.08) == pytest.approx(present_value(regular.dividends, 0.08))
    for k, conversion in [(0, 1), (None, 0.8), (0.1, 0), (0.1, 1.2), (0.1, float("nan"))]:
        with pytest.raises(ValueError):
            zero_growth_sale(5, k, conversion)


def test_index_cache_validated_on_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr("core.valuation_market._INDEX_CACHE", tmp_path)
    frame = pd.DataFrame({
        "日期Date": ["20261229"] * 50, "指数代码 Index Code": ["000016"] * 50,
        "成份券代码Constituent Code": [f"{i:06d}" for i in range(1, 51)],
        "成份券名称Constituent Name": ["样本"] * 50,
    })
    with patch("core.valuation_market._get") as request, patch("pandas.read_excel", return_value=frame):
        request.return_value.content = b"xls"
        online = fetch_index("000016", DAY)
        request.side_effect = requests.ReadTimeout
        cached = fetch_index("000016", DAY)
        assert cached.members == online.members and "缓存" in cached.source
        with pytest.raises(requests.ReadTimeout):
            fetch_index("000016", DAY + timedelta(days=11))
        assert request.call_args.kwargs["timeout"] == (5, 30)


def test_board_scopes_partition_a_shares_without_beijing():
    from core.valuation_market import fetch_board
    codes = ("600519", "605117", "002128", "300750", "301001", "688001", "689009", "920001")
    pool = Universe(tuple(Listing(c, c, c, c) for c in codes), "test", DAY)
    with patch("core.valuation_market.fetch_catalog", return_value=pool):
        assert [m.code for m in fetch_board("sh").members] == list(codes[:2])
        assert [m.code for m in fetch_board("sz").members] == list(codes[2:5])
        assert [m.code for m in fetch_board("star").members] == list(codes[5:7])
        with pytest.raises(ValueError):
            fetch_board("000300")
