import base64
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core.etf_data import EtfData, ETF_UNIVERSE
from core.etf_rotation import run_etf_rotation
from core.research_data import price_fingerprint
from test_multifactor import prices


PAGE = Path(__file__).resolve().parents[1] / "views" / "etf_rotation.py"


def snapshot(count=300):
    frames = dict(zip(ETF_UNIVERSE, prices(count, 6).values()))
    coverage = pd.DataFrame([{
        "code": code, "first_date": str(frame.index[0].date()), "last_date": str(frame.index[-1].date()),
    } for code, frame in frames.items()])
    provenance = {code: {"cache_status": "offline_snapshot", "retrieved_at": "2026-09-30T00:00:00+00:00"}
                  for code in frames}
    return EtfData(frames, coverage, price_fingerprint(frames), provenance, ETF_UNIVERSE)


def setup_page():
    page = AppTest.from_file(str(PAGE), default_timeout=45).run()
    page.date_input[0].set_value(pd.Timestamp("2020-01-01").date())
    page.date_input[1].set_value(pd.Timestamp("2021-06-01").date())
    return page


def chart_values(value):
    if isinstance(value, dict):
        return np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])
    return np.asarray(value, dtype=float).ravel()


def submit_and_confirm(page):
    page.button(key="etf_run").click().run()
    assert not page.exception
    page.button(key="etf_confirm").click().run()


def test_initial_page_labels_the_pool_as_a_preview_not_a_backtest_result():
    with patch("core.etf_data.load_etf_pool") as load:
        page = setup_page()
        assert not page.exception
        assert any(item.value == "回测状态" for item in page.subheader)
        assert any("尚未运行回测" in item.value for item in page.info)
        preview = next(item for item in page.expander if item.label == "研究ETF池预览")
        assert not preview.proto.expanded
        assert list(preview.dataframe[0].value.columns) == ["ETF代码", "名称", "赛道", "跟踪指数"]
        assert not page.metric
        assert not page.get("plotly_chart")
        assert page.button(key="etf_run").label == "运行验证"
        load.assert_not_called()


def test_page_runs_three_accounts_and_preserves_snapshot_on_interaction():
    with patch("core.etf_data.load_etf_pool", return_value=snapshot()) as load, patch(
        "core.market_benchmarks.load_saved_index_history", side_effect=ValueError("No index"),
    ):
        page = setup_page()
        assert not page.exception
        submit_and_confirm(page)
        assert not page.exception
        assert not page.error
        assert len(page.metric) == 4
        assert len(page.tabs) == 4
        report = page.session_state["etf_report"]
        assert json.loads(report)["metadata"]["study"] == "sector_etf_rotation"
        result = page.session_state["etf_result"]
        assert result["history_coverage"]["needs_confirmation"]
        assert any("请求区间：2020-01-01 至 2021-06-01" in item.value for item in page.caption)
        assert any("本结果不覆盖完整请求区间" in item.value for item in page.warning)
        charts = [json.loads(item.proto.spec) for item in page.get("plotly_chart")]
        assert len(charts) == 3
        for chart, field in zip(charts[:2], ("nav", "drawdown")):
            assert len(chart["data"]) == 3
            for trace, account in zip(chart["data"], ("strategy", "price_only", "baseline")):
                assert len(trace["x"]) == len(result["comparison"])
                np.testing.assert_allclose(
                    chart_values(trace["y"]), result["comparison"][f"{field}_{account}"],
                )
        heatmap = charts[2]["data"][0]
        assert heatmap["type"] == "heatmap"
        assert len(heatmap["x"]) == len(heatmap["y"]) == 6
        assert np.isfinite(chart_values(heatmap["z"])).sum() == 30
        assert load.call_count == 1
        page.radio(key="etf_account").set_value("price_only").run()
        assert not page.exception
        assert page.session_state["etf_report"] == report
        assert load.call_count == 1


def test_pending_pool_and_parameter_changes_do_not_relabel_old_results():
    with patch("core.etf_data.load_etf_pool", return_value=snapshot()) as load, patch(
        "core.market_benchmarks.load_saved_index_history", side_effect=ValueError("No index"),
    ):
        page = setup_page()
        submit_and_confirm(page)
        report = page.session_state["etf_report"]
        page.multiselect(key="etf_codes").set_value(list(ETF_UNIVERSE)[:3]).run()
        page.date_input[0].set_value(pd.Timestamp("2020-06-01").date()).run()
        assert not page.exception
        assert page.session_state["etf_report"] == report
        assert len(page.session_state["etf_result"]["metadata"]["codes"]) == 6
        assert any("6 只ETF" in item.value for item in page.caption)
        load.assert_called_once()


def test_failed_resubmission_keeps_the_last_verified_result():
    with patch(
        "core.etf_data.load_etf_pool", side_effect=[snapshot(), RuntimeError("ETF refresh unavailable")],
    ) as load, patch(
        "core.market_benchmarks.load_saved_index_history", side_effect=ValueError("No index"),
    ):
        page = setup_page()
        submit_and_confirm(page)
        report = page.session_state["etf_report"]
        page.button[0].click().run()
        assert not page.exception
        assert any("ETF refresh unavailable" in item.value for item in page.error)
        assert page.session_state["etf_report"] == report
        assert any(item.value == "最近一次验证结果" for item in page.subheader)
        assert len(page.get("plotly_chart")) == 3
        assert load.call_count == 2
        page.radio(key="etf_account").set_value("price_only").run()
        assert not page.exception
        assert any("ETF refresh unavailable" in item.value for item in page.error)
        assert any("上一次成功验证" in item.value for item in page.info)
        assert page.session_state["etf_report"] == report
        assert load.call_count == 2


def test_page_rejects_too_small_a_pool_before_fetch():
    with patch("core.etf_data.load_etf_pool") as load:
        page = setup_page()
        page.multiselect(key="etf_codes").set_value(list(ETF_UNIVERSE)[:2]).run()
        page.button[0].click().run()
        assert not page.exception
        assert page.error
        load.assert_not_called()


def test_shortened_history_requires_confirmation_and_reuses_loaded_snapshot():
    data = snapshot()
    with patch("core.etf_data.load_etf_pool", return_value=data) as load, patch(
        "core.etf_rotation.run_etf_rotation", wraps=run_etf_rotation,
    ) as run, patch("core.market_benchmarks.load_saved_index_history", side_effect=ValueError("No index")):
        page = setup_page()
        page.button(key="etf_run").click().run()
        assert not page.exception
        assert not page.metric
        run.assert_not_called()
        assert page.session_state["etf_pending"]["data"] is data
        assert any(item.value == "历史覆盖检查" for item in page.subheader)
        assert any("等待确认实际区间" in item.value for item in page.info)
        assert any("此前区间未参与回测" in item.value for item in page.warning)
        assert len(page.dataframe) == 2
        assert not any("名称" in table.value.columns for table in page.dataframe)
        elements = list(page.main)
        confirm_index = next(i for i, node in enumerate(elements) if getattr(node, "key", None) == "etf_confirm")
        first_table_index = next(i for i, node in enumerate(elements) if node.type == "dataframe")
        assert confirm_index < first_table_index
        details = next(item for item in page.expander if item.label == "历史覆盖明细")
        assert not details.proto.expanded
        eligibility = page.dataframe[0].value
        assert "首次可入选" in eligibility.columns
        assert len(eligibility) == 6
        assert "请求区间内最早可回测日" in page.dataframe[1].value.columns
        page.button(key="etf_confirm").click().run()
        assert not page.exception
        assert not page.error
        load.assert_called_once()
        run.assert_called_once()
        assert run.call_args.args[0] is data.prices
        assert "etf_pending" not in page.session_state
        assert len(page.metric) == 4
        assert not any("等待确认" in item.value or "尚未运行" in item.value for item in page.info)
        assert not any(item.label == "研究ETF池预览" for item in page.expander)


def test_cancelling_coverage_does_not_execute():
    with patch("core.etf_data.load_etf_pool", return_value=snapshot()) as load, patch(
        "core.etf_rotation.run_etf_rotation",
    ) as run:
        page = setup_page()
        page.button(key="etf_run").click().run()
        page.button(key="etf_cancel").click().run()
        assert not page.exception
        assert not page.metric
        assert "etf_pending" not in page.session_state
        assert any("已取消" in item.value for item in page.info)
        page.run()
        assert any("已取消" in item.value for item in page.info)
        assert not page.metric
        run.assert_not_called()
        load.assert_called_once()


@pytest.mark.parametrize("change", ["pool", "date", "holdings", "factor", "window", "cost", "offline"])
def test_editing_inputs_invalidates_pending_confirmation(change):
    with patch("core.etf_data.load_etf_pool", return_value=snapshot()) as load, patch(
        "core.etf_rotation.run_etf_rotation",
    ) as run:
        page = setup_page()
        page.button(key="etf_run").click().run()
        if change == "pool":
            page.multiselect(key="etf_codes").set_value(list(ETF_UNIVERSE)[:3]).run()
        elif change == "date":
            page.date_input[0].set_value(pd.Timestamp("2020-06-01").date()).run()
        elif change == "holdings":
            page.number_input[1].set_value(4).run()
        elif change == "factor":
            page.number_input[3].set_value(0.5).run()
        elif change == "window":
            page.selectbox[0].set_value(60).run()
        elif change == "cost":
            page.number_input[6].set_value(5.0).run()
        else:
            page.checkbox(key="etf_offline").check().run()
        assert not page.exception
        assert "etf_pending" not in page.session_state
        assert not any(button.key == "etf_confirm" for button in page.button)
        assert any("确认已失效" in item.value for item in page.info)
        assert any("当前参数尚未运行回测" in item.value for item in page.info)
        run.assert_not_called()
        load.assert_called_once()


def test_failed_new_inspection_discards_old_pending_confirmation_and_clears_progress():
    with patch("core.etf_data.load_etf_pool", side_effect=[snapshot(), RuntimeError("Refresh failed")]), patch(
        "core.etf_rotation.run_etf_rotation",
    ) as run:
        page = setup_page()
        page.button(key="etf_run").click().run()
        page.button(key="etf_run").click().run()
        assert not page.exception
        assert "etf_pending" not in page.session_state
        assert any("Refresh failed" in item.value for item in page.error)
        assert not page.get("progress")
        run.assert_not_called()


def test_complete_coverage_runs_directly():
    with patch("core.etf_data.load_etf_pool", return_value=snapshot()) as load, patch(
        "core.market_benchmarks.load_saved_index_history", side_effect=ValueError("No index"),
    ):
        page = setup_page()
        page.date_input[0].set_value(pd.Timestamp("2020-06-01").date())
        page.date_input[1].set_value(pd.Timestamp("2020-12-31").date())
        page.button(key="etf_run").click().run()
        assert not page.exception
        assert not page.error
        assert len(page.metric) == 4
        assert "etf_pending" not in page.session_state
        assert not page.session_state["etf_result"]["history_coverage"]["needs_confirmation"]
        load.assert_called_once()


def test_insufficient_warmup_displays_diagnostics_without_running():
    with patch("core.etf_data.load_etf_pool", return_value=snapshot(40)), patch(
        "core.etf_rotation.run_etf_rotation",
    ) as run:
        page = setup_page()
        page.button(key="etf_run").click().run()
        assert not page.exception
        assert page.error
        assert page.button(key="etf_confirm").disabled
        assert not page.metric
        assert page.dataframe[0].value["首次可入选"].eq("暂无").all()
        assert next(item for item in page.expander if item.label == "历史覆盖明细").proto.expanded
        assert not any("等待确认" in item.value for item in page.info)
        run.assert_not_called()


def test_failed_confirmation_keeps_previous_report_and_pending_snapshot_for_retry():
    with patch("core.etf_data.load_etf_pool", return_value=snapshot()) as load, patch(
        "core.market_benchmarks.load_saved_index_history", side_effect=ValueError("No index"),
    ):
        page = setup_page()
        submit_and_confirm(page)
        report = page.session_state["etf_report"]
        page.button(key="etf_run").click().run()
        with patch("core.etf_rotation.run_etf_rotation", side_effect=RuntimeError("Account failed")):
            page.button(key="etf_confirm").click().run()
        assert not page.exception
        assert any("Account failed" in item.value for item in page.error)
        assert any("上一次成功验证" in item.value for item in page.info)
        assert page.session_state["etf_report"] == report
        assert "etf_pending" in page.session_state
        assert len(page.get("plotly_chart")) == 3
        page.button(key="etf_confirm").click().run()
        assert not page.exception
        assert not page.error
        assert "etf_pending" not in page.session_state
        assert load.call_count == 2


def test_legacy_session_result_without_coverage_still_renders():
    with patch("core.etf_data.load_etf_pool", return_value=snapshot()), patch(
        "core.market_benchmarks.load_saved_index_history", side_effect=ValueError("No index"),
    ):
        page = setup_page()
        submit_and_confirm(page)
        del page.session_state["etf_result"]["history_coverage"]
        page.run()
        assert not page.exception
        assert len(page.metric) == 4
        assert any("缺少逐只历史覆盖诊断" in item.value for item in page.warning)


def test_page_discloses_failure_and_does_not_render_fake_results():
    with patch("core.etf_data.load_etf_pool", side_effect=RuntimeError("ETF unavailable")):
        page = setup_page()
        page.button[0].click().run()
        assert not page.exception
        assert any("ETF unavailable" in error.value for error in page.error)
        assert not page.metric


def test_failure_state_survives_reruns_and_clears_when_new_inspection_succeeds():
    with patch(
        "core.etf_data.load_etf_pool", side_effect=[RuntimeError("ETF unavailable"), snapshot()],
    ) as load:
        page = setup_page()
        page.button(key="etf_run").click().run()
        assert not page.exception
        assert any("上次验证失败" in item.value for item in page.info)
        page.run()
        assert any("ETF unavailable" in item.value for item in page.error)
        assert any("上次验证失败" in item.value for item in page.info)
        assert not page.metric
        load.assert_called_once()
        page.button(key="etf_run").click().run()
        assert not page.exception
        assert not page.error
        assert not any("上次验证失败" in item.value for item in page.info)
        assert any("等待确认实际区间" in item.value for item in page.info)
        assert load.call_count == 2


def test_offline_mode_and_conflicting_refresh():
    with patch("core.etf_data.load_etf_pool") as load:
        page = setup_page()
        page.checkbox(key="etf_offline").check()
        page.checkbox(key="etf_refresh").check()
        page.button[0].click().run()
        assert not page.exception
        assert page.error
        load.assert_not_called()
