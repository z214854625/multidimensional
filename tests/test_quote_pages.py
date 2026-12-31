from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from test_stock_data import history, quote


VIEWS = Path(__file__).resolve().parents[1] / "views"


def daily_frame():
    frame = history(80)
    frame["date"] = pd.bdate_range(end="2026-09-29", periods=80).strftime("%Y-%m-%d")
    frame.attrs.update(source="Sina", volume_unit="shares", cache_status="network")
    return frame


def test_detail_shows_quote_date_separately_and_refreshes_both_feeds():
    with (
        patch("core.data_loader.get_realtime_quote_fresh", return_value={**quote(), "cache_status": "network"}) as price,
        patch("core.data_loader.get_kline", return_value=daily_frame()) as bars,
    ):
        page = AppTest.from_file(str(VIEWS / "detail.py"), default_timeout=30).run()
        page.text_input(key="det_code").set_value("688012")
        page.button(key="det_load").click().run()
        assert not page.exception
        assert page.metric[0].value == "318.55"
        assert page.metric[0].label == "最新报价（不复权）"
        assert page.metric[3].value == "2026-09-29"
        assert bars.call_args.kwargs["adjust"] == ""
        assert any("2026-09-30T15:00:00+08:00" in item.value for item in page.caption)
        assert any("日线仅截至2026-09-29" in item.value for item in page.warning)
        page.button(key="det_refresh").click().run()
        assert not page.exception
        assert price.call_args.kwargs["force_refresh"] is True
        assert bars.call_args.kwargs["force_refresh"] is True


def test_detail_quote_survives_history_failure_and_adjustment_changes():
    with (
        patch("core.data_loader.get_realtime_quote_fresh", return_value={**quote(), "cache_status": "network"}),
        patch("core.data_loader.get_kline", side_effect=RuntimeError("daily feed offline")),
    ):
        page = AppTest.from_file(str(VIEWS / "detail.py"), default_timeout=30).run()
        page.selectbox(key="det_adjust").set_value("hfq")
        page.button(key="det_load").click().run()
        assert not page.exception
        assert page.metric[0].value == "318.55"
        assert page.metric[0].label == "最新报价（不复权）"
        assert any("daily feed offline" in item.value for item in page.error)


def test_detail_never_labels_failed_legacy_quote_as_latest():
    with (
        patch("core.data_loader.get_realtime_quote_fresh", return_value={
            **quote(), "latest_price": 375.2, "quote_time": None, "quote_kind": "unknown",
            "cache_status": "fallback_cache", "fetched_at": 1784791771.6858373, "warning": "offline",
        }),
        patch("core.data_loader.get_kline", return_value=daily_frame()),
    ):
        page = AppTest.from_file(str(VIEWS / "detail.py"), default_timeout=30).run()
        page.button(key="det_load").click().run()
        assert not page.exception
        assert page.metric[0].label == "缓存参考价"
        assert any("2026-07-23" in item.value and "非当前行情" in item.value for item in page.warning)


def test_search_results_keep_timestamp_and_survive_add_button_rerun():
    result = pd.DataFrame([{
        **quote(), "cache_status": "network", "quote_status": "接口报价",
    }])
    with (
        patch("core.data_loader.get_spot_last_refresh", return_value=1784791771.6858373),
        patch("core.data_loader.search_stocks", return_value=result),
        patch("core.data_loader.refresh_realtime_quotes", return_value=result) as refresh,
        patch("core.watchlist.list_all", return_value=[]),
        patch("core.watchlist.add") as add,
    ):
        page = AppTest.from_file(str(VIEWS / "dashboard.py"), default_timeout=30).run()
        page.text_input(key="wl_query").set_value("688012")
        page.button(key="wl_search_btn").click().run()
        assert not page.exception
        assert page.dataframe[0].value["报价时间"].iloc[0] == quote()["quote_time"]
        page.button(key="wl_add").click().run()
        assert not page.exception
        add.assert_called_once_with("688012", "A", "AMEC")
        assert len(page.dataframe) == 1
        page.button(key="wl_refresh_btn").click().run()
        assert refresh.call_args.kwargs["force_refresh"] is True


def test_watchlist_uses_fresh_quote_and_explicit_refresh():
    with (
        patch("core.data_loader.get_spot_last_refresh", return_value=None),
        patch("core.watchlist.list_all", return_value=[{"code": "688012", "market": "A", "name": "AMEC"}]),
        patch("core.data_loader.get_realtime_quote_fresh", return_value={**quote(), "cache_status": "network"}) as price,
    ):
        page = AppTest.from_file(str(VIEWS / "dashboard.py"), default_timeout=30).run()
        assert not page.exception
        assert page.dataframe[0].value["报价"].iloc[0] == 318.55
        assert page.dataframe[0].value["报价时间"].iloc[0] == quote()["quote_time"]
        page.button(key="wl_quote_refresh").click().run()
        assert not page.exception
        assert price.call_args.kwargs["force_refresh"] is True


def test_legacy_backtest_discloses_history_fallback():
    frame = daily_frame()
    frame.attrs.update(cache_status="fallback_cache", warning="offline")
    with (
        patch("core.data_loader.get_kline", return_value=frame),
        patch("core.data_loader.get_index_kline", return_value=pd.DataFrame()),
    ):
        page = AppTest.from_file(str(VIEWS / "backtest.py"), default_timeout=30).run()
        page.button(key="bt_run").click().run()
        assert not page.exception
        assert any("本次使用旧缓存" in item.value for item in page.warning)
        assert any("2026-09-29" in item.value for item in page.caption)


def test_trend_discloses_history_fallback():
    frame = daily_frame()
    frame.attrs.update(cache_status="fallback_cache", warning="offline")
    with patch("core.data_loader.get_kline", return_value=frame):
        page = AppTest.from_file(str(VIEWS / "trend.py"), default_timeout=30).run()
        page.button(key="tr_run").click().run()
        assert not page.exception
        assert any("本次使用旧缓存" in item.value for item in page.warning)
        assert any("2026-09-29" in item.value for item in page.caption)
