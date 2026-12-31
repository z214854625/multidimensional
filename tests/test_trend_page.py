import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from test_trend_scorer import prices


PAGE = Path(__file__).resolve().parents[1] / "views" / "trend.py"


def start_page():
    page = AppTest.from_file(str(PAGE), default_timeout=30).run()
    page.text_input(key="tr_code").set_value("688012")
    page.button(key="tr_run").click().run()
    assert not page.exception
    assert not page.error
    return page


def chart(page, index=0):
    return json.loads(page.get("plotly_chart")[index].proto.spec)


def test_price_and_ma_lines_and_score_history_are_really_in_the_charts():
    frame = prices()
    with patch("core.data_loader.get_kline", return_value=frame) as load:
        page = start_page()
        assert page.title[0].value == "技术信号汇总"
        assert len(page.get("plotly_chart")) == 2
        traces = chart(page)["data"]
        assert [trace["name"] for trace in traces[:4]] == ["收盘价", "MA5", "MA20", "MA60"]
        assert len(traces[0]["x"]) == 120
        assert traces[0]["y"] == pytest.approx(frame.close.tail(120).tolist())
        assert all(value is not None for value in traces[3]["y"])
        assert chart(page, 1)["data"][0]["name"] == "每日触发评分"
        assert len(page.metric) == 4
        assert "/ 4.7" in page.metric[2].value
        assert "最近触发日期" in page.dataframe[0].value.columns
        load.assert_called_once_with("688012", "A", adjust="qfq", force_refresh=False)


def test_result_survives_rerun_and_chart_controls_without_new_network_request():
    with patch("core.data_loader.get_kline", return_value=prices()) as load:
        page = start_page()
        score = page.metric[2].value
        page.run()
        assert len(page.get("plotly_chart")) == 2
        assert page.metric[2].value == score
        page.button_group(key="tr_window").set_value("近60日").run()
        assert len(chart(page)["data"][0]["x"]) == 60
        page.button_group(key="tr_chart_mode").set_value("K线").run()
        assert chart(page)["data"][0]["type"] == "candlestick"
        page.multiselect(key="tr_ma").set_value(["MA20"]).run()
        names = [trace["name"] for trace in chart(page)["data"]]
        assert "MA20" in names
        assert "MA5" not in names and "MA60" not in names
        page.checkbox(key="tr_show_signals").uncheck().run()
        assert [trace["name"] for trace in chart(page)["data"]] == ["K线", "MA20"]
        assert not page.exception
        load.assert_called_once()


def test_form_changes_do_not_relabel_an_old_stock_or_recompute_before_submission():
    with patch("core.data_loader.get_kline", return_value=prices()) as load:
        page = start_page()
        original = page.session_state["tr_snapshot"]["result"]["score"]
        page.text_input(key="tr_code").set_value("600519").run()
        assert page.session_state["tr_snapshot"]["code"] == "688012"
        assert page.session_state["tr_snapshot"]["result"]["score"] == original
        load.assert_called_once()
        page.checkbox(key="tr_force_refresh").check()
        page.button(key="tr_run").click().run()
        assert page.session_state["tr_snapshot"]["code"] == "600519"
        assert load.call_args.kwargs["force_refresh"] is True
        assert load.call_count == 2


def test_short_history_still_draws_price_instead_of_disappearing():
    with patch("core.data_loader.get_kline", return_value=prices(20)):
        page = start_page()
        assert len(page.get("plotly_chart")) == 1
        assert len(chart(page)["data"][0]["x"]) == 20
        assert page.metric[2].value == "N/A"
        assert any("至少60条" in item.value for item in page.warning)


def test_single_price_or_first_score_is_a_visible_point():
    with patch("core.data_loader.get_kline", return_value=prices(1)):
        page = start_page()
        assert chart(page)["data"][0]["mode"] == "lines+markers"
        assert page.metric[2].value == "N/A"
    with patch("core.data_loader.get_kline", return_value=prices(60)):
        page = start_page()
        trace = chart(page, 1)["data"][0]
        assert trace["mode"] == "lines+markers"
        assert sum(value is not None for value in trace["y"]) == 1


def test_no_signal_still_has_a_trend_chart_and_distinct_ma_structure():
    with patch("core.data_loader.get_kline", return_value=prices(mode="up")):
        page = start_page()
        assert page.metric[1].value == "多头排列"
        assert page.metric[2].value == "+0.00 / 4.7"
        assert any("无新触发" in item.value for item in page.caption)
        assert len(page.get("plotly_chart")) == 2


def test_failure_preserves_previous_result_with_explicit_identity_and_warning():
    with patch("core.data_loader.get_kline", side_effect=[prices(), RuntimeError("offline")]):
        page = start_page()
        page.text_input(key="tr_code").set_value("600519")
        page.button(key="tr_run").click().run()
        assert not page.exception
        assert any("600519" in item.value and "offline" in item.value for item in page.error)
        assert page.session_state["tr_snapshot"]["code"] == "688012"
        assert any("上次成功查询" in item.value for item in page.warning)
        assert len(page.get("plotly_chart")) == 2


def test_empty_response_has_a_clear_message_instead_of_an_empty_result():
    with patch("core.data_loader.get_kline", return_value=pd.DataFrame()):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        page.button(key="tr_run").click().run()
        assert not page.exception
        assert any("未取得日线" in item.value for item in page.error)
        assert not page.get("plotly_chart")


def test_failed_strategy_keeps_price_chart_but_never_fabricates_score_curve():
    with (
        patch("core.data_loader.get_kline", return_value=prices()),
        patch("core.trend_scorer.MacdStrategy.generate_signals", side_effect=ValueError("MACD failure")),
    ):
        page = start_page()
        assert len(page.get("plotly_chart")) == 1
        assert page.metric[2].value == "N/A"
        assert any("MACD failure" in item.value for item in page.warning)
        assert any("部分策略计算失败" in item.value for item in page.info)
