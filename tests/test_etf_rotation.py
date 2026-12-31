from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from core.etf_rotation import (
    CorrelationConfig, choose_diversified, correlation_at, inspect_etf_coverage, return_history,
    rotation_markdown, run_etf_rotation,
)
from core.portfolio_backtest import PortfolioConfig, report_json
from core.research_data import normalize_prices, price_fingerprint
from test_multifactor import fast_factors, prices


def correlation(**changes):
    return CorrelationConfig(window=20, min_observations=15, **changes)


def portfolio(**changes):
    return PortfolioConfig(top_n=3, rebalance_every=10, sell_tax=0, **changes)


def run(frames=None, **kwargs):
    return run_etf_rotation(
        prices(160, 6) if frames is None else frames,
        fast_factors(), kwargs.pop("config", portfolio()),
        kwargs.pop("correlation", correlation()), **kwargs,
    )


def test_three_accounts_reconcile_and_share_dates_and_candidates():
    result = run()
    for account in ("strategy", "price_only", "baseline"):
        assert result["account_audits"][account]["passed"]
        assert result[account]["equity"].date.equals(result["strategy"]["equity"].date)
        assert result[account]["equity"].cash.min() >= -1e-6
        assert (result[account]["orders"].date > result[account]["orders"].signal_date).all()
    for date, frame in result["selections"].groupby("date"):
        assert len(frame) == result["schedule"].set_index("date").loc[date, "eligible"]
        assert set(frame.code) == set(result["eligibility"].query("date == @date and eligible").code)
    assert result["metadata"]["protocol"]["portfolio"]["sell_tax"] == 0
    assert not result["metadata"]["efficacy_established"]


def test_ceiling_one_matches_price_only_and_every_pair_is_within_ceiling():
    result = run(correlation=correlation(max_correlation=1))
    assert_frame_equal(result["strategy"]["equity"], result["price_only"]["equity"])
    result = run(correlation=correlation(max_correlation=0.2))
    for row in result["schedule"].itertuples():
        assert pd.isna(row.selected_max_correlation) or row.selected_max_correlation <= 0.2 + 1e-12


def test_identical_etfs_leave_unused_slots_in_cash_not_concentrated():
    frames = prices(160, 3)
    frames = {code: frames["000000"].copy() for code in frames}
    result = run(frames)
    assert set(result["schedule"].selected) == {1}
    np.testing.assert_allclose(result["schedule"].target_cash, 1 - 0.98 / 3)
    assert set(result["selections"].query("selected").code) == {"000000"}
    assert set(result["selections"].query("not selected").reason) == {"correlation_above_ceiling"}
    assert set(result["selections"].query("selected").target_weight.round(8)) == {round(0.98 / 3, 8)}


def test_negative_correlation_is_accepted_and_unknown_correlation_is_not_zero():
    candidates = pd.DataFrame({"code": ["a", "b", "c", "d"], "score": [4, 3, 2, 1]})
    matrix = pd.DataFrame([
        [1, -0.9, np.nan, 0.8],
        [-0.9, 1, np.nan, 0.0],
        [np.nan, np.nan, 1, 0.0],
        [0.8, 0.0, 0.0, 1],
    ], index=list("abcd"), columns=list("abcd"))
    counts = pd.DataFrame(20, index=matrix.index, columns=matrix.columns)
    targets, ranking = choose_diversified(candidates, matrix, counts, correlation(), portfolio())
    assert list(targets) == ["a", "b"]
    assert ranking.reason.tolist() == ["selected", "selected", "insufficient_pair_history", "correlation_above_ceiling"]
    assert sum(targets.values()) < 0.98


def test_pair_overlap_minimum_is_enforced_even_with_a_finite_correlation():
    candidates = pd.DataFrame({"code": ["a", "b"], "score": [2, 1]})
    matrix = pd.DataFrame([[1, 0], [0, 1]], index=["a", "b"], columns=["a", "b"])
    counts = pd.DataFrame([[20, 14], [14, 20]], index=matrix.index, columns=matrix.columns)
    targets, ranking = choose_diversified(candidates, matrix, counts, correlation(), portfolio())
    assert list(targets) == ["a"]
    assert ranking.reason.iloc[1] == "insufficient_pair_history"


def test_returns_not_prices_and_missing_bars_never_forward_filled():
    frames = prices(40, 3)
    missing = frames["000000"].index[20]
    after = frames["000000"].index[21]
    frames["000000"] = frames["000000"].drop(missing)
    returns = return_history(frames)
    assert pd.isna(returns.loc[missing, "000000"])
    assert pd.isna(returns.loc[after, "000000"])
    matrix, counts, sample = correlation_at(returns, returns.index[-1], correlation())
    expected = returns.tail(20).corr(min_periods=15)
    assert_frame_equal(matrix, expected)
    assert counts.loc["000000", "000001"] == 18
    assert len(sample) == 20


def test_future_changes_do_not_change_past_allocations_correlations_or_accounts():
    frames = prices(160, 6)
    prefix_end = frames["000000"].index[109]
    prefix = {code: frame.loc[:prefix_end] for code, frame in frames.items()}
    changed = {code: frame.copy() for code, frame in frames.items()}
    for frame in changed.values():
        frame.loc[frame.index > prefix_end, ["open", "high", "low", "close"]] *= 5
    a, b = run(prefix), run(changed)
    for key in ("selections", "correlations", "eligibility"):
        assert_frame_equal(a[key], b[key][b[key].date <= prefix_end].reset_index(drop=True))
    for account in ("strategy", "price_only", "baseline"):
        for key in ("equity", "orders", "holdings"):
            assert_frame_equal(a[account][key], b[account][key][b[account][key].date <= prefix_end].reset_index(drop=True))


def test_common_cutoff_does_not_use_a_stale_tail_and_internal_gaps_remain():
    frames = prices(160, 6)
    frames["000000"] = frames["000000"].iloc[:-10]
    missing = frames["000001"].index[100]
    frames["000001"] = frames["000001"].drop(missing)
    result = run(frames, config=portfolio(end="2021-01-01"))
    assert result["metadata"]["actual_end"] == str(frames["000000"].index[-1].date())
    coverage = result["data_audit"]["coverage"].set_index("code")
    assert coverage.loc["000002", "trimmed_tail_rows"] == 10
    assert coverage.loc["000001", "internal_missing_sessions"] == 1
    assert result["metadata"]["warnings"][-1].startswith("Requested end")


def test_insufficient_universe_has_explicit_cash_targets_for_all_accounts():
    frames = prices(80, 3)
    for frame in frames.values():
        frame.iloc[25, frame.columns.get_loc("volume")] = 0
    result = run(frames, config=replace(portfolio(), rebalance_every=1))
    schedule = result["schedule"]
    assert "insufficient_universe_cash" in set(schedule.status)
    date = schedule.query("status == 'insufficient_universe_cash'").date.iloc[0]
    for account in ("strategy", "price_only", "baseline"):
        sales = result[account]["orders"].query("signal_date == @date")
        assert not sales.empty
        assert set(sales.side) == {"sell"}


def test_max_weight_caps_slots_without_redistribution():
    result = run(config=portfolio(max_weight=0.1))
    chosen = result["selections"].query("selected")
    assert set(chosen.target_weight) == {0.1}
    assert (result["schedule"].target_cash >= 0.7 - 1e-12).all()


def test_adjusted_price_scale_invariance():
    frames = prices(100, 4)
    scaled = {code: frame.copy() for code, frame in frames.items()}
    for multiplier, frame in enumerate(scaled.values(), 3):
        frame.loc[:, ["open", "high", "low", "close"]] *= multiplier
    a, b = run(frames), run(scaled)
    assert_frame_equal(a["selections"][["date", "code", "selected"]], b["selections"][["date", "code", "selected"]])
    for key in ("strategy", "price_only", "baseline"):
        np.testing.assert_allclose(a[key]["equity"].nav, b[key]["equity"].nav, rtol=1e-10)


def test_index_calendar_mismatch_is_disclosed_without_affecting_accounts():
    frames = prices(100, 4)
    frame = frames["000000"].reset_index().rename(columns={"index": "date"})
    a = run(frames)
    b = run(frames, indices={
        "csi300": {"history": frame[["date", "close"]]},
        "csi500": {"history": frame.iloc[:-2][["date", "close"]]},
    })
    assert b["market_benchmarks"]["csi300"]["status"] == "ok"
    assert b["market_benchmarks"]["csi500"]["status"] == "unavailable"
    assert_frame_equal(a["strategy"]["equity"], b["strategy"]["equity"])


def test_frozen_export_replays_precisely_and_is_finite():
    result = run()
    exported = json.loads(report_json(result))
    frames = normalize_prices({code: pd.DataFrame(rows) for code, rows in exported["frozen_prices"].items()})
    assert price_fingerprint(frames) == result["metadata"]["fingerprint"]
    replay = run(frames)
    for account in ("strategy", "price_only", "baseline"):
        assert_frame_equal(result[account]["equity"], replay[account]["equity"])
    assert "NaN" not in report_json(result)
    assert "Infinity" not in report_json(result)
    assert "not evidence of stable excess return" in rotation_markdown(result)


@pytest.mark.parametrize("kwargs", [
    {"window": 0}, {"min_observations": 2}, {"window": 20, "min_observations": 21},
    {"window": 120.5}, {"max_correlation": float("nan")},
    {"max_correlation": 1.1}, {"max_correlation": -1.1},
])
def test_invalid_correlation_config(kwargs):
    with pytest.raises(ValueError):
        CorrelationConfig(**kwargs).validate()


def test_short_constant_and_small_universes_rejected():
    with pytest.raises(ValueError, match="warmup"):
        run(prices(10, 4))
    with pytest.raises(ValueError, match="at least"):
        run(prices(100, 2))
    frames = prices(100, 3)
    for frame in frames.values():
        frame[["open", "close"]] = 10
        frame["high"], frame["low"] = 11, 9
    with pytest.raises(ValueError, match="warmup"):
        run(frames)


def test_coverage_inspection_matches_execution_without_running_accounts():
    frames = prices(160, 6)
    config = portfolio(start="2020-01-01", end="2021-01-01")
    with patch("core.etf_rotation._run_engine", side_effect=AssertionError("Inspection ran an account")):
        coverage = inspect_etf_coverage(frames, fast_factors(), config, correlation())
    result = run(frames, config=config)
    assert coverage["actual_start"] == result["metadata"]["actual_start"]
    assert coverage["actual_end"] == result["metadata"]["actual_end"]
    assert coverage["start_limited"] and coverage["end_limited"]
    assert coverage["needs_confirmation"] and coverage["runnable"]
    assert coverage["requested_start"] == "2020-01-01"
    assert coverage["min_observations"] == 15
    assert coverage["sessions"] == len(result["comparison"])
    for key in ("etfs", "holding_start_dates"):
        assert_frame_equal(coverage[key], result["history_coverage"][key])
    exported = json.loads(report_json(result))
    assert exported["history_coverage"]["actual_start"] == coverage["actual_start"]
    assert len(exported["history_coverage"]["etfs"]) == 6
    text = rotation_markdown(result)
    assert "Requested window: 2020-01-01 to 2021-01-01" in text
    assert "## Eligibility Coverage" in text


def test_late_etfs_shift_start_only_when_required_by_minimum_universe():
    frames = prices(180, 6)
    dates = frames["000000"].index
    for code, offset in zip(frames, (0, 0, 30, 60, 90, 120)):
        frames[code] = frames[code].iloc[offset:]
    config = replace(portfolio(start="2020-01-01"), top_n=6, min_universe=6)
    coverage = inspect_etf_coverage(frames, fast_factors(), config, correlation())
    assert coverage["actual_start"] == str(dates[135].date())
    table = coverage["etfs"].set_index("code")
    assert table.loc["000005", "first_bar"] == str(dates[120].date())
    assert table.loc["000005", "first_factor_eligible"] == str(dates[130].date())
    assert table.loc["000005", "first_correlation_eligible"] == str(dates[135].date())
    starts = coverage["holding_start_dates"].set_index("top_n")
    assert starts.earliest_start.tolist() == [str(dates[n].date()) for n in (45, 45, 45, 75, 105, 135)]
    assert starts.min_universe.tolist() == [3, 3, 3, 4, 5, 6]
    for top_n in (3, 4, 5, 6):
        result = run(frames, config=replace(config, top_n=top_n, min_universe=top_n))
        assert result["metadata"]["actual_start"] == starts.loc[top_n, "earliest_start"]


@pytest.mark.parametrize("count", [10, 16])
def test_coverage_explains_insufficient_history_without_fake_runnable_dates(count):
    coverage = inspect_etf_coverage(
        prices(count, 3), fast_factors(), portfolio(), correlation(),
    )
    assert not coverage["runnable"]
    assert coverage["sessions"] == (0 if count == 10 else 1)
    assert coverage["etfs"].shape[0] == 3
    assert coverage["holding_start_dates"].earliest_start.isna().all()


def test_non_observed_start_is_not_misreported_as_warmup_truncation():
    frames = prices(160, 3)
    config = portfolio(start="2020-05-02", end="2020-06-01")  # Saturday to Monday.
    coverage = inspect_etf_coverage(frames, fast_factors(), config, correlation())
    assert coverage["actual_start"] == "2020-05-04"
    assert coverage["first_requested_observation"] == "2020-05-04"
    assert not coverage["start_limited"]
    assert not coverage["needs_confirmation"]
    assert coverage["runnable"]


def test_coverage_obeys_requested_and_common_cutoffs_and_keeps_input_untouched():
    frames = prices(160, 4)
    dates = frames["000000"].index
    frames["000000"] = frames["000000"].iloc[:-20]
    before = price_fingerprint(frames)
    for end, expected in (("2021-01-01", dates[139]), (str(dates[110].date()), dates[110])):
        config = portfolio(start="2020-01-01", end=end)
        coverage = inspect_etf_coverage(frames, fast_factors(), config, correlation())
        assert coverage["actual_end"] == str(expected.date())
        assert coverage["etfs"].last_bar.eq(str(expected.date())).all()
        assert coverage["actual_end"] == run(frames, config=config)["metadata"]["actual_end"]
    assert price_fingerprint(frames) == before
