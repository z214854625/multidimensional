from copy import deepcopy
from dataclasses import replace
import json
import sqlite3
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from core.factors import FACTOR_NAMES, factor_panel
from core.market_benchmarks import load_saved_index_history
from core.portfolio_backtest import PortfolioConfig, report_json, run_validation
from core.price_factor_validation import (
    VARIANTS, _scenario_plan, account_audit, audit_inputs,
    run_price_factor_study, study_markdown, variant_config,
)
from core.research_data import load_cached_prices, normalize_prices, price_fingerprint
from test_market_benchmarks import history, snapshot, stock_snapshot
from test_multifactor import fast_factors, flat_prices, prices


@pytest.fixture(scope="module")
def primary_study():
    frames = prices(85)
    dates = frames["000000"].index
    indices = {"csi300": {"history": history(dates), "provenance": {"source": "test"}}}
    return run_price_factor_study(
        frames, fast_factors(), PortfolioConfig(top_n=2, rebalance_every=10),
        full_sensitivity=False, indices=indices,
    )


def test_seven_fixed_equal_weight_subsets_preserve_windows():
    assert len(VARIANTS) == 7
    assert len(set(VARIANTS.values())) == 7
    for name, weights in VARIANTS.items():
        config = variant_config(name, fast_factors())
        assert tuple(config.weights.values()) == weights
        assert config.momentum_window == 10
        assert config.reversal_window == 3
        config.validate()


def test_common_eligibility_keeps_cohorts_and_ranks_identical():
    frames = prices(85)
    frames["000000"] = frames["000000"].drop(frames["000000"].index[40])
    expected = factor_panel(frames, fast_factors())
    for variant in VARIANTS:
        actual = factor_panel(
            frames, variant_config(variant, fast_factors()), eligibility_factors=FACTOR_NAMES,
        )
        assert_frame_equal(actual.drop(columns="score"), expected.drop(columns="score"))
    reversal = variant_config("reversal", fast_factors())
    ordinary = factor_panel(frames, reversal)
    matched = factor_panel(frames, reversal, eligibility_factors=FACTOR_NAMES)
    assert ordinary.query("eligible").date.min() < matched.query("eligible").date.min()


@pytest.mark.parametrize("required", [(), ("momentum",), (*FACTOR_NAMES, "unknown")])
def test_invalid_eligibility_contract_rejected(required):
    with pytest.raises(ValueError, match="Eligibility"):
        factor_panel(prices(), fast_factors(), eligibility_factors=required)


def test_common_cutoff_retains_internal_gaps_and_never_mutates_input():
    frames = prices(85)
    dates = frames["000000"].index
    frames["000000"] = frames["000000"].iloc[:-5]
    frames["000001"] = frames["000001"].drop(dates[35])
    before = deepcopy(frames)
    clipped, audit = audit_inputs(frames, PortfolioConfig(start=str(dates[20].date())))
    assert audit["common_end"] == str(dates[-6].date())
    assert audit["calendar_sessions"] == 60
    assert audit["coverage"].trimmed_tail_rows.sum() == 15
    assert audit["coverage"].internal_missing_sessions.sum() == 1
    assert audit["gaps"].iloc[0].date == str(dates[35].date())
    assert dates[35] not in clipped["000001"].index
    assert clipped["000000"].index[0] == dates[0]
    for code in frames:
        assert_frame_equal(frames[code], before[code])
    assert audit["source_fingerprint"] != audit["used_fingerprint"]


def test_requested_end_and_pre_history_gaps_are_explicit():
    frames = prices(85)
    dates = frames["000000"].index
    frames["000000"] = frames["000000"].iloc[10:]
    clipped, audit = audit_inputs(frames, PortfolioConfig(end=str(dates[50].date())))
    assert audit["common_end"] == str(dates[50].date())
    assert audit["coverage"].pre_history_sessions.sum() == 10
    assert audit["coverage"].internal_missing_sessions.sum() == 0
    assert all(frame.index[-1] == dates[50] for frame in clipped.values())


def test_invalid_common_window_fails_before_experiments():
    with pytest.raises(ValueError, match="fewer than two"):
        run_price_factor_study(prices(), config=PortfolioConfig(start="2030-01-01"))
    with pytest.raises(ValueError, match="No overlapping"):
        audit_inputs(prices(), PortfolioConfig(end="2010-01-01"))


def test_primary_cohort_account_and_baseline_checks(primary_study):
    study = primary_study
    assert study["metadata"]["experiments_completed"] == 7
    assert study["metadata"]["efficacy_established"] is False
    assert study["metadata"]["account_audits_passed"]
    assert study["metadata"]["matched_cohort_checks_passed"]
    assert study["metadata"]["market_calendar_status"] == "matched_saved_indices"
    assert study["summary"].baseline_return.nunique() == 1
    assert study["summary"].start.nunique() == study["summary"].end.nunique() == 1
    baseline = study["primary_reports"]["all_three"]["baseline"]["equity"]
    for result in study["primary_reports"].values():
        assert_frame_equal(result["baseline"]["equity"], baseline)
        for account in ("strategy", "baseline"):
            assert account_audit(result[account])["passed"]
        assert result["metadata"]["eligibility_factors"] == list(FACTOR_NAMES)


@pytest.mark.parametrize("field", ["cash", "equity", "commission", "slippage_cost", "nav", "daily_return"])
def test_account_audit_detects_corrupt_daily_balances(primary_study, field):
    book = deepcopy(primary_study["primary_reports"]["all_three"]["strategy"])
    book["equity"].loc[book["equity"].index[-1], field] += 100
    assert not account_audit(book)["passed"]


def test_account_audit_detects_units_and_execution_date_corruption(primary_study):
    original = primary_study["primary_reports"]["all_three"]["strategy"]
    book = deepcopy(original)
    book["holdings"].loc[0, "units"] += 10
    assert not account_audit(book)["passed"]
    book = deepcopy(original)
    book["orders"].loc[0, "signal_date"] = book["orders"].loc[0, "date"]
    assert not account_audit(book)["next_session_only"]


def test_deterministic_complete_scenario_plan():
    frames = prices(680, stocks=7)
    for frame in frames.values():
        frame.index = pd.bdate_range("2024-01-02", periods=len(frame))
    config = PortfolioConfig(start="2024-01-01", end="2026-07-23")
    plan = _scenario_plan(frames, config, True)
    assert len(plan) == 147
    assert plan == _scenario_plan(frames, config, True)
    assert len({row["id"] for row in plan}) == 147
    families = pd.Series([row["family"] for row in plan]).value_counts().to_dict()
    assert families == {
        "primary": 7, "cost_frequency": 56, "holding_count": 14,
        "time_block": 21, "leave_one_out": 49,
    }
    assert _scenario_plan(frames, config, False) == plan[:7]
    assert all(row["excluded_code"] in frames for row in plan if row["family"] == "leave_one_out")
    blocks = [row for row in plan if row["family"] == "time_block"]
    assert blocks[0]["start"] == "2024-01-02"
    assert blocks[-1]["end"] == "2026-07-23"
    assert all(
        row.get("rebalance_every") != config.rebalance_every or row["cost"] != "base"
        for row in plan if row["family"] == "cost_frequency"
    )


def test_horizon_labels_are_disjoint_and_truncated(primary_study):
    study = primary_study
    assert len(study["horizon_summary"]) == 21
    dates = pd.DatetimeIndex(study["primary_reports"]["all_three"]["comparison"].date)
    for key, diagnostic in study["horizon_diagnostics"].items():
        horizon = int(key.rsplit("_", 1)[-1])
        coverage = diagnostic["label_coverage"]
        positions = dates.get_indexer(coverage.date)
        assert np.all(np.diff(positions) == horizon)
        too_late = positions + 1 + horizon >= len(dates)
        assert coverage.loc[too_late, "labeled"].eq(0).all()


def test_lossless_snapshot_protocol_and_markdown_roundtrip(primary_study):
    text = report_json(primary_study)
    assert "NaN" not in text and "Infinity" not in text
    exported = json.loads(text)
    frames = normalize_prices({
        code: pd.DataFrame(records) for code, records in exported["input_snapshot"].items()
    })
    assert price_fingerprint(frames) == exported["data_audit"]["used_fingerprint"]
    assert len(exported["metadata"]["protocol_hash"]) == 64
    assert text == report_json(primary_study)
    replay = run_validation(
        frames, variant_config("all_three", fast_factors()), PortfolioConfig(top_n=2, rebalance_every=10),
        eligibility_factors=FACTOR_NAMES,
    )
    assert_frame_equal(replay["strategy"]["equity"], primary_study["primary_reports"]["all_three"]["strategy"]["equity"])
    markdown = study_markdown(primary_study)
    assert "沪深300" in markdown
    assert "未证明策略具有稳定超额收益" in markdown
    assert "同池等权" in markdown


def test_missing_index_session_is_reported_not_filled():
    frames = prices(35)
    dates = frames["000000"].index
    index = history(dates).drop(20)
    study = run_price_factor_study(
        frames, fast_factors(), PortfolioConfig(), full_sensitivity=False,
        indices={"csi300": {"history": index}},
    )
    assert study["metadata"]["market_calendar_status"] == "mismatch"
    assert study["index_summary"].status.eq("unavailable").all()
    assert study["index_summary"].index_return.isna().all()
    assert study["data_audit"]["index_calendar_checks"]["csi300"]["missing_sessions"] == 1


def test_all_stocks_missing_a_session_detected_by_saved_index():
    frames = prices(35)
    dates = frames["000000"].index
    frames = {code: frame.drop(dates[20]) for code, frame in frames.items()}
    study = run_price_factor_study(
        frames, fast_factors(), PortfolioConfig(), full_sensitivity=False,
        indices={"csi300": {"history": history(dates)}},
    )
    assert study["data_audit"]["coverage"].internal_missing_sessions.sum() == 0
    assert study["metadata"]["market_calendar_status"] == "mismatch"
    assert study["data_audit"]["index_calendar_checks"]["csi300"]["extra_index_sessions"] == 1


def test_full_suite_costs_and_exclusions_on_flat_prices():
    frames = flat_prices(30, stocks=4)
    config = PortfolioConfig(top_n=2, rebalance_every=20)
    study = run_price_factor_study(frames, fast_factors(), config)
    summary = study["summary"]
    assert study["metadata"]["experiments_completed"] == len(study["protocol"]["experiments"])
    assert summary.account_audit_passed.all()
    for variant in VARIANTS:
        related = summary[summary.variant.eq(variant)]
        primary = related[related.family.eq("primary")].iloc[0]
        costs = related[related.family.eq("cost_frequency") & related.rebalance_every.eq(20)].set_index("cost")
        assert costs.loc["zero", "strategy_return"] == pytest.approx(0)
        assert costs.loc["stress_2x", "strategy_return"] < primary.strategy_return < 0
    exclusions = summary[summary.family.eq("leave_one_out")]
    assert len(exclusions) == 28
    assert exclusions.stocks.eq(3).all()
    assert "not_checked" == study["metadata"]["market_calendar_status"]
    assert study_markdown(study)


def test_year_block_keeps_prehistory_but_never_future_labels():
    frames = prices(90)
    for frame in frames.values():
        frame.index = pd.bdate_range("2020-11-02", periods=len(frame))
    cfg = PortfolioConfig(start="2020-11-02", end="2021-03-05")
    clipped, audit = audit_inputs(frames, cfg)
    cfg = replace(cfg, end=audit["common_end"])
    plan = _scenario_plan(clipped, cfg, True)
    block = next(row for row in plan if row["family"] == "time_block" and row["start"] == "2021-01-01")
    result = run_validation(
        clipped, variant_config(block["variant"], fast_factors()),
        replace(cfg, start=block["start"], end=block["end"]), eligibility_factors=FACTOR_NAMES,
    )
    assert result["metadata"]["actual_start"] == "2021-01-01"
    assert result["strategy"]["equity"].iloc[0].cash == cfg.initial_cash
    assert result["strategy"]["orders"].date.min() > pd.Timestamp("2021-01-01")
    assert result["diagnostics"]["label_coverage"].iloc[-1].labeled == 0


def test_stale_saved_index_is_read_only_and_never_refreshed(tmp_path):
    saved = snapshot(age=1000)
    path = tmp_path / "csi300.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    before = path.read_bytes()
    with patch("core.market_benchmarks._fetch_online") as network:
        frame, provenance = load_saved_index_history("csi300", tmp_path)
    network.assert_not_called()
    assert_frame_equal(frame, history())
    assert path.read_bytes() == before
    assert provenance["cache_status"] == "offline_snapshot"
    assert provenance["retrieved_at"] == saved["retrieved_at"]


def test_corrupt_saved_index_is_rejected_without_network(tmp_path):
    saved = snapshot()
    saved["observations"][0]["close"] = 999
    (tmp_path / "csi300.json").write_text(json.dumps(saved), encoding="utf-8")
    with patch("core.market_benchmarks._fetch_online") as network:
        with pytest.raises(ValueError, match="checksum"):
            load_saved_index_history("csi300", tmp_path)
    network.assert_not_called()


def test_cli_existing_directory_is_preserved_before_loading(tmp_path):
    from validate_price_factors import main

    marker = tmp_path / "keep.txt"
    marker.write_text("original", encoding="utf-8")
    with (
        patch("sys.argv", ["validate_price_factors.py", "--output-dir", str(tmp_path)]),
        patch("validate_price_factors.load_cached_prices") as load,
        pytest.raises(SystemExit) as stopped,
    ):
        main()
    assert stopped.value.code == 2
    load.assert_not_called()
    assert marker.read_text(encoding="utf-8") == "original"


def test_cli_primary_only_writes_self_contained_report(tmp_path, capsys):
    from validate_price_factors import main

    destination = tmp_path / "new_report"
    with (
        patch("sys.argv", [
            "validate_price_factors.py", "--start", "2020-01-01",
            "--primary-only", "--output-dir", str(destination),
            "--index-cache-dir", str(tmp_path / "missing_indices"),
        ]),
        patch("validate_price_factors.load_cached_prices", return_value=stock_snapshot()),
        patch("core.market_benchmarks._fetch_online") as network,
    ):
        main()
    network.assert_not_called()
    text = capsys.readouterr().out
    assert "Completed: 7 experiments" in text
    assert "efficacy NOT established" in text
    exported = json.loads((destination / "report.json").read_text(encoding="utf-8"))
    assert exported["input_snapshot"]
    assert set(exported["index_load_errors"]) == {"csi300", "csi500"}
    assert "csi500" in (destination / "REPORT.md").read_text(encoding="utf-8")


def test_database_inventory_and_prices_share_one_read_snapshot(tmp_path):
    path = tmp_path / "research.db"
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE spot_cache (market TEXT, code TEXT, name TEXT)")
        conn.execute("""CREATE TABLE kline (
            market TEXT, code TEXT, date TEXT, open REAL, high REAL, low REAL,
            close REAL, volume REAL, adjust TEXT)""")
        conn.execute("INSERT INTO kline VALUES ('A','000001','2020-01-01',10,11,9,10,100,'qfq')")
    original_read = pd.read_sql_query

    def read_then_change_inventory(sql, conn, *args, **kwargs):
        frame = original_read(sql, conn, *args, **kwargs)
        if "GROUP BY" in sql:
            with sqlite3.connect(path) as writer:
                writer.execute("UPDATE kline SET open=20, high=21, low=19, close=20")
                writer.execute("INSERT INTO kline VALUES ('A','000001','2020-01-02',20,21,19,20,100,'qfq')")
        return frame

    with patch("core.research_data.pd.read_sql_query", side_effect=read_then_change_inventory):
        data = load_cached_prices(db_path=path)
    assert data.coverage.rows.tolist() == [1]
    assert data.prices["000001"].close.tolist() == [10]
    updated = load_cached_prices(db_path=path)
    assert updated.coverage.rows.tolist() == [2]
    assert updated.prices["000001"].close.tolist() == [20, 20]
