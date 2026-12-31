from datetime import datetime, timedelta, timezone
import json
import subprocess
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from core.market_benchmarks import (
    BENCHMARKS, SOURCE, _fetch_online, _fingerprint, _records, add_market_benchmarks,
    compare_index, load_index_history, normalize_index,
)
from core.portfolio_backtest import report_json, run_validation
from core.research_data import ResearchData, price_fingerprint
from test_multifactor import fast_factors, prices


def history(dates=None):
    dates = pd.bdate_range("2020-12-29", periods=6) if dates is None else dates
    return pd.DataFrame({"date": dates, "close": np.arange(len(dates)) * 10.0 + 100.0})


def strategy(frame):
    return pd.DataFrame({
        "date": frame.date, "nav": np.linspace(1.0, 1.25, len(frame)),
        "daily_return": pd.Series(np.linspace(1.0, 1.25, len(frame))).pct_change().fillna(0.0),
    })


def snapshot(frame=None, key="csi300", age=0):
    records = _records(history() if frame is None else frame)
    return {
        "schema_version": 1, "symbol": BENCHMARKS[key]["symbol"],
        "source": SOURCE, "akshare_version": "test",
        "retrieved_at": (datetime.now(timezone.utc) - timedelta(days=age)).isoformat(),
        "fingerprint": _fingerprint(records), "observations": records,
    }


def test_close_reference_same_dates_first_day_and_annual_boundary():
    frame = history()
    result = compare_index(strategy(frame), frame)
    assert result["status"] == "ok"
    assert result["metrics"]["total_return"] == pytest.approx(0.5)
    assert result["metrics"]["total_return_difference"] == pytest.approx(-0.25)
    assert result["metrics"]["relative_total_return"] == pytest.approx(1.25 / 1.5 - 1)
    assert result["metrics"]["annual_return"] == pytest.approx(1.5 ** (252 / 5) - 1)
    assert result["curve"].nav.iloc[0] == 1
    assert result["curve"].daily_return.iloc[0] == 0
    assert result["yearly"].iloc[0].benchmark_return == pytest.approx(0.2)
    assert result["yearly"].iloc[1].benchmark_return == pytest.approx(1.5 / 1.2 - 1)


@pytest.mark.parametrize("position", [0, 2, -1])
def test_missing_index_dates_never_fill_or_shorten_window(position):
    frame = history()
    result = compare_index(strategy(frame), frame.drop(frame.index[position]))
    assert result["status"] == "unavailable"
    assert result["metrics"] is None
    assert result["coverage"]["missing_sessions"] == 1
    assert "curve" not in result


def test_stock_calendar_missing_an_entire_index_session_is_disclosed():
    frame = history()
    result = compare_index(strategy(frame).drop(2), frame)
    assert result["status"] == "unavailable"
    assert result["coverage"]["extra_index_sessions"] == 1


def test_extra_history_outside_window_never_changes_comparison():
    frame = history()
    before = frame.iloc[[0]].assign(date=pd.Timestamp("2019-01-01"), close=1.0)
    after = frame.iloc[[-1]].assign(date=pd.Timestamp("2029-01-01"), close=100000.0)
    expanded = pd.concat([before, frame, after])
    a = compare_index(strategy(frame), frame)
    b = compare_index(strategy(frame), expanded)
    assert a["metrics"] == b["metrics"]
    assert_frame_equal(a["curve"], b["curve"])
    assert_frame_equal(a["observations"], b["observations"].reset_index(drop=True))


@pytest.mark.parametrize("bad_close", [0, -1, float("inf"), float("nan"), "bad"])
def test_invalid_prices_rejected(bad_close):
    frame = history().astype({"close": object})
    frame.loc[0, "close"] = bad_close
    with pytest.raises(ValueError):
        normalize_index(frame)


def test_duplicate_and_intraday_dates_rejected():
    frame = history()
    with pytest.raises(ValueError, match="duplicate"):
        normalize_index(pd.concat([frame, frame.iloc[[0]]]))
    frame.loc[0, "date"] += pd.Timedelta(hours=12)
    with pytest.raises(ValueError, match="daily"):
        normalize_index(frame)


def test_flat_index_has_no_sharpe_and_valid_relative_return():
    frame = history().assign(close=100.0)
    result = compare_index(strategy(frame), frame)
    assert result["metrics"]["total_return"] == 0
    assert result["metrics"]["sharpe_zero_rf"] is None
    assert result["metrics"]["relative_total_return"] == pytest.approx(0.25)


def test_network_snapshot_then_cache_hit_preserves_provenance(tmp_path):
    saved = snapshot()
    with patch("core.market_benchmarks._fetch_online", return_value=saved) as fetch:
        a, meta_a = load_index_history("csi300", "2020-12-29", "2021-01-05", tmp_path)
        b, meta_b = load_index_history("csi300", "2020-12-29", "2021-01-05", tmp_path)
    assert fetch.call_count == 1
    assert_frame_equal(a, b)
    assert meta_a["cache_status"] == "network"
    assert meta_b["cache_status"] == "fresh_cache"
    assert meta_a["fingerprint"] == meta_b["fingerprint"]
    assert json.loads((tmp_path / "csi300.json").read_text()) == saved


def test_stale_cache_fallback_warns_and_does_not_rewrite_timestamp(tmp_path):
    saved = snapshot(age=2)
    path = tmp_path / "csi300.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    before = path.read_bytes()
    with patch("core.market_benchmarks._fetch_online", side_effect=subprocess.TimeoutExpired("worker", 35)):
        _, metadata = load_index_history("csi300", "2020-12-29", "2021-01-05", tmp_path)
    assert metadata["cache_status"] == "fallback_cache"
    assert metadata["warnings"]
    assert metadata["retrieved_at"] == saved["retrieved_at"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("corruption", ["checksum", "identity", "object"])
def test_invalid_cache_is_not_used_as_offline_fallback(tmp_path, corruption):
    saved = snapshot()
    if corruption == "checksum":
        saved["observations"][0]["close"] = 999
    elif corruption == "identity":
        saved["symbol"] = "sh000905"
    else:
        saved = []
    (tmp_path / "csi300.json").write_text(json.dumps(saved), encoding="utf-8")
    with patch("core.market_benchmarks._fetch_online", side_effect=ValueError("offline")):
        with pytest.raises(RuntimeError, match="fetch failed"):
            load_index_history("csi300", "2020-12-29", "2021-01-05", tmp_path)


def test_fetch_timeout_is_bounded_and_source_error_is_visible():
    with patch("core.market_benchmarks.subprocess.run", side_effect=subprocess.TimeoutExpired("worker", 35)) as run:
        with pytest.raises(subprocess.TimeoutExpired):
            _fetch_online("csi300")
    assert run.call_args.kwargs["timeout"] == 35
    assert run.call_args.kwargs["capture_output"]


def test_forced_refresh_and_incomplete_fresh_cache_attempt_network(tmp_path):
    saved = snapshot()
    (tmp_path / "csi300.json").write_text(json.dumps(saved), encoding="utf-8")
    with patch("core.market_benchmarks._fetch_online", return_value=saved) as fetch:
        load_index_history("csi300", "2020-12-29", "2021-01-05", tmp_path, refresh=True)
        load_index_history("csi300", "2020-12-29", "2021-02-01", tmp_path)
    assert fetch.call_count == 2


def test_unwritable_cache_keeps_online_result_with_warning(tmp_path):
    with (
        patch("core.market_benchmarks._fetch_online", return_value=snapshot()),
        patch("core.market_benchmarks._write_cache", side_effect=OSError("read-only")),
    ):
        _, metadata = load_index_history("csi300", "2020-12-29", "2021-01-05", tmp_path)
    assert metadata["cache_status"] == "network"
    assert "not saved" in metadata["warnings"][0]


def test_index_references_never_change_selection_baseline_or_accounts():
    original = run_validation(prices(), fast_factors())
    before = report_json(original)
    frame = history(original["strategy"]["equity"].date)
    frame["close"] += 0.12345678912345
    provenance = {"source": SOURCE, "cache_status": "network", "warnings": []}
    with patch("core.market_benchmarks.load_index_history", return_value=(frame, provenance)):
        result = add_market_benchmarks(original)
    assert report_json(original) == before
    assert result["strategy"] is original["strategy"]
    assert result["baseline"] is original["baseline"]
    assert result["comparison_metrics"] == original["comparison_metrics"]
    exported = json.loads(report_json(result))
    assert exported["metadata"]["schema_version"] == 2
    assert exported["metadata"]["benchmark_policy"]["primary_market_reference"] == "csi300"
    for reference in exported["market_benchmarks"].values():
        assert reference["status"] == "ok"
        assert len(reference["input_fingerprint"]) == 64
        assert _fingerprint(reference["observations"]) == reference["input_fingerprint"]
        assert reference["observations"][0]["close"] == float(frame.close.iloc[0])
        reconstructed = pd.DataFrame(reference["observations"])
        repeated = compare_index(original["strategy"]["equity"], reconstructed)
        assert repeated["metrics"]["total_return"] == pytest.approx(reference["metrics"]["total_return"])


def test_one_failed_index_does_not_replace_primary_or_block_other_index():
    original = run_validation(prices(), fast_factors())
    frame = history(original["strategy"]["equity"].date)
    with patch("core.market_benchmarks.load_index_history", side_effect=[RuntimeError("offline"), (frame, {})]):
        result = add_market_benchmarks(original)
    assert result["market_benchmarks"]["csi300"]["status"] == "unavailable"
    assert result["market_benchmarks"]["csi500"]["status"] == "ok"
    assert result["metadata"]["benchmark_policy"]["primary_market_reference"] == "csi300"
    assert result["baseline"] is original["baseline"]


def test_disabled_indices_are_offline_and_primary_choice_is_explicit():
    original = run_validation(prices(), fast_factors())
    with patch("core.market_benchmarks.load_index_history") as load:
        result = add_market_benchmarks(original, primary="csi500", enabled=False)
    load.assert_not_called()
    assert result["metadata"]["benchmark_policy"]["primary_market_reference"] == "csi500"
    assert all(ref["status"] == "disabled" for ref in result["market_benchmarks"].values())


def stock_snapshot():
    frames = prices(80)
    coverage = pd.DataFrame([{
        "code": code, "name": code, "adjust": "qfq", "rows": len(frame),
        "first_date": str(frame.index[0].date()), "last_date": str(frame.index[-1].date()),
    } for code, frame in frames.items()])
    return ResearchData(frames, coverage, price_fingerprint(frames))


def test_cli_offline_json_and_explicit_primary(capsys):
    from validate_portfolio import main

    with (
        patch("sys.argv", ["validate_portfolio.py", "--start", "2020-01-01", "--json",
                           "--no-market-benchmarks", "--primary-benchmark", "csi500"]),
        patch("validate_portfolio.load_cached_prices", return_value=stock_snapshot()),
        patch("core.market_benchmarks.load_index_history") as fetch,
    ):
        main()
    fetch.assert_not_called()
    exported = json.loads(capsys.readouterr().out)
    assert exported["metadata"]["schema_version"] == 2
    assert exported["metadata"]["benchmark_policy"]["primary_market_reference"] == "csi500"
    assert exported["market_benchmarks"]["csi300"]["status"] == "disabled"


def test_cli_exports_both_indices_and_names_selection_control(tmp_path, capsys):
    from validate_portfolio import main

    data = stock_snapshot()
    frame = history(data.prices["000000"].index)
    destination = tmp_path / "report.json"
    with (
        patch("sys.argv", ["validate_portfolio.py", "--start", "2020-01-01", "--output", str(destination)]),
        patch("validate_portfolio.load_cached_prices", return_value=data),
        patch("core.market_benchmarks.load_index_history", return_value=(frame, {})),
    ):
        main()
    text = capsys.readouterr().out
    assert "SAME-POOL EQUAL WEIGHT (selection control)" in text
    assert "CSI 300 (sh000300): ok" in text
    assert "CSI 500 (sh000905): ok" in text
    assert "Strategy minus same-pool equal weight:" in text
    exported = json.loads(destination.read_text(encoding="utf-8"))
    assert all(ref["status"] == "ok" for ref in exported["market_benchmarks"].values())


def test_cli_preserves_existing_output_file(tmp_path):
    from validate_portfolio import main

    destination = tmp_path / "report.json"
    destination.write_text("original", encoding="utf-8")
    with (
        patch("sys.argv", ["validate_portfolio.py", "--start", "2020-01-01",
                           "--no-market-benchmarks", "--output", str(destination)]),
        patch("validate_portfolio.load_cached_prices", return_value=stock_snapshot()),
        pytest.raises(SystemExit) as stopped,
    ):
        main()
    assert stopped.value.code == 2
    assert destination.read_text(encoding="utf-8") == "original"
