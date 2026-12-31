from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from core.stock_quotes import CHINA_TZ
from core.stock_valuation import five_prices
from core.valuation_comparison import benchmark_labels
from core.valuation_market import Listing, Quote, Report, Universe
from core.valuation_report import build_report, report_csv, report_html
from core.valuation_screen import ScreenConfig, projected_paths


PAGE = Path(__file__).resolve().parents[1] / "views" / "valuation.py"


@pytest.fixture(autouse=True)
def isolate_scan_archive(tmp_path, monkeypatch):
    monkeypatch.setattr("core.valuation_snapshot.ARCHIVE", tmp_path)


def test_board_defaults_and_detail_uses_saved_inputs_without_refetching():
    now = datetime.now(CHINA_TZ)
    member = Listing("688001", "估值样例", "sh688001", "688001")
    report = Report(10, "CNY", now.date() - timedelta(days=180), now.date() - timedelta(days=120),
                    "年报扣非基本 EPS", "白酒", False)
    settings = ScreenConfig()
    paths, _ = projected_paths(10, settings)
    value = five_prices(paths, settings.target, settings.floor)["dual"]
    with (
        patch("core.valuation_market.fetch_catalog", return_value=Universe((member,), "新浪财经", now.date())) as catalog,
        patch("core.valuation_market.fetch_quotes", return_value=({"688001": Quote(value * 1.01, now, "CNY")}, 0)) as quotes,
        patch("core.valuation_market.fetch_reports", return_value={"688001": report}) as reports,
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        assert not page.exception
        assert page.selectbox(key="valuation_scope").value == "sh"
        assert page.radio(key="valuation_parameter_mode").value == "逐股估值"
        page.radio(key="valuation_parameter_mode").set_value("统一参数").run()
        catalog.assert_not_called()
        page.selectbox(key="valuation_scope").set_value("star")
        page.button[0].click().run()
        assert not page.exception
        catalog.assert_called_once_with("A")
        quotes.assert_called_once_with("A", (member,))
        reports.assert_called_once_with("A", now.date(), ("688001",))
        assert page.dataframe[0].value["初筛门槛"].iloc[0] == pytest.approx(value)
        assert any("全量导出明细 ZIP（1 只）" == b.label for b in page.get("download_button"))
        snapshot = page.session_state["valuation_scan"]
        stock = snapshot["stocks"].iloc[0].to_dict()
        report = build_report(snapshot, {**stock, "name": "=1+2/<script>alert(1)</script>"})
        content = report_html(report).decode()
        assert "统一情景假设" in content and "季度财报" not in content and "参数推导" not in content
        assert "统一默认值" in content and "科创板" in content
        assert "<script>" not in content and "&lt;script&gt;" in content
        assert "/" not in report.filename and report_csv(report).decode("utf-8-sig").startswith("'=1+2")
        page.query_params["stock"] = "A:688001"
        page.run()
        assert not page.exception
        assert page.title[0].value == "估值样例 · 688001"
        assert any("年报扣非基本 EPS" in frame.value.to_string() for frame in page.dataframe)
        assert any("双门槛 = min" in caption.value for caption in page.caption)
        assert any("初筛上限" in frame.value for frame in page.dataframe)
        assert not any("价格上限" in frame.value for frame in page.dataframe)
        assert any("每股合计现值" in frame.value.columns for frame in page.dataframe)
        page.button[0].click().run()
        assert not page.exception
        assert page.selectbox(key="valuation_scope").value == "star"
        assert page.dataframe[0].value["初筛门槛"].iloc[0] == pytest.approx(value)
        assert page.selectbox(key="valuation_benchmark").value == "threshold"
        page.selectbox(key="valuation_benchmark").set_value("flat_80").run()
        assert not page.exception and page.metric[-1].value == "0"
        page.radio(key="valuation_filter_direction").set_value("全部已估值").run()
        table = page.dataframe[0].value
        label = benchmark_labels(False)["flat_80"]
        assert table[label].iloc[0] == pytest.approx(stock["flat_80"])
        assert table["初筛门槛"].iloc[0] == pytest.approx(value)
        assert table["筛选差距 (%)"].iloc[0] == pytest.approx((stock["price"] / stock["flat_80"] - 1) * 100)
        assert table["初筛差距 (%)"].iloc[0] == pytest.approx(1.0)
        page.query_params["stock"] = "A:688001"
        page.run()
        assert not page.exception and page.metric[1].label == label
        comparison = next(f.value for f in page.dataframe if "估值对照" in f.value)
        assert comparison["筛选价"].tolist() == [stock[k] for k in benchmark_labels(False)]
        selected = build_report(page.session_state["valuation_scan"], stock)
        assert selected.metrics[label] == stock["flat_80"]
        for content in (report_html(selected).decode(), report_csv(selected).decode("utf-8-sig")):
            assert "归零对照" in content and "筛选依据" in content and label in content
            assert "目标所需 EPS 复合增速" in content and "稳定现金转化率" in content
        page.button[0].click().run()
        assert page.selectbox(key="valuation_benchmark").value == "flat_80"
        assert quotes.call_count == 1 and reports.call_count == 1


def test_manual_page_runs_tencent_example_only_as_an_unverified_trial():
    page = AppTest.from_file(str(PAGE), default_timeout=30).run()
    page.radio[0].set_value("个股五价").run()
    page.radio[1].set_value("腾讯附录（演示）").run()
    page.button[0].click().run()
    assert not page.exception and not page.error
    assert "未出正式 B 五价" in page.warning[0].value
    assert not any("价格上限" in frame.value for frame in page.dataframe)
    result = next(frame.value for frame in page.dataframe if "输出" in frame.value)
    assert result.set_index("输出").loc["双门槛试算", "试算上限"] == "329.934847"
    assert result.set_index("输出").loc["加权试算", "试算上限"] == "未启用"
    repair = next(frame.value for frame in page.dataframe if "路径" in frame.value)
    assert repair.set_index("路径").loc["仅持有期修复", "试算上限"] == pytest.approx(335.830755)
    comparison = next(frame.value for frame in page.dataframe if "差额 C − B" in frame.value)
    assert comparison["差额 C − B"].iloc[-1] == pytest.approx(8.253144)
    page.radio[3].set_value("repair").run()
    assert not page.exception
    assert any("持续修复路径" in caption.value for caption in page.caption)
    page.radio[2].set_value("固定退出 PE").run()
    page.button[0].click().run()
    assert not page.exception and not page.error
    fixed = next(frame.value for frame in page.dataframe if "价格上限" in frame.value)
    assert float(fixed.set_index("输出").loc["基准价", "价格上限"]) == pytest.approx(350.830493)


def test_reverse_only_page_does_not_require_forward_valuation():
    def fill_dividends(frame, **kwargs):
        frame["d"] = 4.
        return frame

    page = AppTest.from_file(str(PAGE), default_timeout=30).run()
    page.radio[0].set_value("个股五价").run()
    with patch("streamlit.data_editor", side_effect=fill_dividends):
        page.radio[2].set_value("仅反推现价").run()
        page.number_input(key="reverse_years").set_value(1).run()
        inputs = {"测试买价 P": 100., "退出对应股数": 1., "退出汇率 x": 1., "退出时另计净权益 Z": 10.,
                  "股权资本成本 k (%)": 10.}
        for widget in page.number_input:
            if widget.label in inputs:
                widget.set_value(inputs[widget.label])
        page.text_input[0].set_value("3，4")
        page.button[0].click().run()
        assert not page.exception and not page.error
        metrics = {item.label: item.value for item in page.metric}
        assert metrics["所需除息卖价"] == "104"
        assert metrics["第 4 年所需 FCFE"] == "9.5796"
        assert any("暂不反推 R" in item.value for item in page.caption)


def test_manual_verified_budget_and_history_control_price_visibility():
    def fill_tables(frame, *, key, **kwargs):
        if "_past_" in key or "_base" in key:
            for col in frame.columns:
                if col not in ("earnings", "quoted_dividend", "dividend_fx"):
                    frame[col] = {"profit": 100., "operating_cash": 100., "diluted_shares": 1.,
                                  "dividend_shares": 1., "fx": 1., "planned_dividends": 5.}.get(col, 0.)
            if key.endswith("_post"):
                frame["earnings"] = [100., 101.]
                frame["capex"] = [10., 10.1]
        return frame

    with patch("streamlit.data_editor", side_effect=fill_tables):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        page.radio[0].set_value("个股五价").run()
        prefix = "valuation_manual_0_1_5_0"
        for which in ("equity", "cash", "stable"):
            page.text_input(key=f"{prefix}_{which}_ref").set_value("已对账的资料")
        page.checkbox(key=f"{prefix}_confirmed").check()
        for key, value in {"b": 0., "adjust": 0., "q": 100., "z": 0., "shares": 1., "fx": 1., "k": 10., "r": 10.}.items():
            page.number_input(key=f"{prefix}_base_{key}").set_value(value)
        next(widget for widget in page.number_input if widget.label == "测试买价").set_value(100.)
        page.button[0].click().run()
        assert not page.exception and not page.error
        assert any("数值检查通过" in msg.value for msg in page.success)
        assert any("价格上限" in frame.value for frame in page.dataframe)
        page.number_input(key=f"{prefix}_base_r").set_value(20.)
        page.button[0].click().run()
        assert not page.exception and not page.error
        assert "净再投资率" in page.warning[0].value
        assert not any("价格上限" in frame.value for frame in page.dataframe)
