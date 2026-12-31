from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from core.research_data import ResearchData, price_fingerprint
from test_multifactor import prices
import pandas as pd
import json


PAGE = Path(__file__).resolve().parents[1] / "views" / "multifactor.py"


def snapshot():
    frames = prices(200)
    coverage = pd.DataFrame([{
        "code": code, "name": code, "adjust": "qfq", "rows": len(frame),
        "first_date": str(frame.index[0].date()), "last_date": str(frame.index[-1].date()),
    } for code, frame in frames.items()])
    return ResearchData(frames, coverage, price_fingerprint(frames))


def index_history(data):
    frame = data.prices["000000"].reset_index().rename(columns={"index": "date"})
    return frame[["date", "close"]], {
        "source": "test", "retrieved_at": "2026-09-30T00:00:00+00:00",
        "cache_status": "fresh_cache", "warnings": [],
    }


def test_page_runs_and_keeps_result_during_interaction():
    data = snapshot()
    with (
        patch("core.research_data.cache_inventory", return_value=data.coverage),
        patch("core.research_data.load_cached_prices", return_value=data),
        patch("core.market_benchmarks.load_index_history", return_value=index_history(data)) as load_indices,
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        assert not page.exception
        page.button[0].click().run()
        assert not page.exception
        assert not page.error
        assert len(page.metric) == 4
        assert len(page.tabs) == 5
        assert page.metric[1].label == "沪深300累计收益"
        report = page.session_state["mf_report"]
        exported = json.loads(report)
        assert all(ref["status"] == "ok" for ref in exported["market_benchmarks"].values())
        assert load_indices.call_count == 2
        page.checkbox[-1].check().run()
        assert not page.exception
        assert page.session_state["mf_report"] == report
        assert load_indices.call_count == 2


def test_page_rejects_zero_factor_weights_without_crashing():
    data = snapshot()
    with (
        patch("core.research_data.cache_inventory", return_value=data.coverage),
        patch("core.research_data.load_cached_prices", return_value=data),
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        for widget in page.number_input[4:7]:
            widget.set_value(0.0)
        page.button[0].click().run()
        assert not page.exception
        assert page.error
        assert not page.metric


def test_index_failure_keeps_stock_results_and_does_not_silently_switch_primary():
    data = snapshot()
    with (
        patch("core.research_data.cache_inventory", return_value=data.coverage),
        patch("core.research_data.load_cached_prices", return_value=data),
        patch("core.market_benchmarks.load_index_history", side_effect=[RuntimeError("offline"), index_history(data)]),
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        page.button[0].click().run()
        assert not page.exception
        assert not page.error
        assert page.metric[1].label == "沪深300累计收益"
        assert page.metric[1].value == "N/A"
        assert page.metric[2].value == "N/A"
        assert any("沪深300不可比较" in item.value for item in page.warning)
        report = json.loads(page.session_state["mf_report"])
        assert report["baseline"]["metrics"]["total_return"] is not None
        assert report["market_benchmarks"]["csi500"]["status"] == "ok"


def test_explicit_primary_switch_is_applied_only_after_submission():
    data = snapshot()
    with (
        patch("core.research_data.cache_inventory", return_value=data.coverage),
        patch("core.research_data.load_cached_prices", return_value=data),
        patch("core.market_benchmarks.load_index_history", return_value=index_history(data)),
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        page.button[0].click().run()
        page.selectbox(key="mf_primary_benchmark").set_value("csi500").run()
        assert page.metric[1].label == "沪深300累计收益"
        page.button[0].click().run()
        assert not page.exception
        assert page.metric[1].label == "中证500累计收益"
        assert json.loads(page.session_state["mf_report"])["metadata"]["benchmark_policy"]["primary_market_reference"] == "csi500"


def test_offline_page_never_fetches_indices():
    data = snapshot()
    with (
        patch("core.research_data.cache_inventory", return_value=data.coverage),
        patch("core.research_data.load_cached_prices", return_value=data),
        patch("core.market_benchmarks.load_index_history") as fetch,
    ):
        page = AppTest.from_file(str(PAGE), default_timeout=30).run()
        page.checkbox(key="mf_market_enabled").uncheck()
        page.button[0].click().run()
        assert not page.exception
        assert not page.error
        assert page.metric[1].value == "N/A"
        fetch.assert_not_called()
