import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from core.factors import FactorConfig, factor_diagnostics, factor_panel
from core.portfolio_backtest import (
    PortfolioConfig, _run_engine, report_json, run_validation,
)
from core.research_data import cache_inventory, load_cached_prices, normalize_prices


def prices(count=100, stocks=4):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=count)
    result = {}
    for number in range(stocks):
        close = (20 + number * 10) * np.cumprod(1 + rng.normal(0.001, 0.02, count))
        opens = close * (1 + rng.normal(0, 0.005, count))
        result[str(number).zfill(6)] = pd.DataFrame({
            "open": opens, "high": np.maximum(opens, close) * 1.02,
            "low": np.minimum(opens, close) * 0.98, "close": close, "volume": 10000.0,
        }, index=dates)
    return result


def fast_factors(**kwargs):
    return FactorConfig(momentum_window=10, momentum_skip=2, reversal_window=3, volatility_window=5, **kwargs)


def flat_prices(count=6, stocks=3):
    frames = prices(count, stocks)
    for frame in frames.values():
        frame.loc[:, ["open", "close"]] = 10.0
        frame["high"] = 11.0
        frame["low"] = 9.0
    return frames


def no_costs(**kwargs):
    return PortfolioConfig(
        commission=0.0, sell_tax=0.0, slippage=0.0, cash_reserve=0.0, **kwargs,
    )


def test_factor_values_and_deterministic_ties():
    frames = flat_prices(80)
    panel = factor_panel(frames)
    valid = panel[panel.eligible]
    assert valid.date.min() == frames["000000"].index[63]
    assert (valid.score == 0).all()
    result = run_validation(frames, config=no_costs(top_n=1))
    selected = result["selections"].query("selected")
    assert set(selected.code) == {"000000"}
    assert result["diagnostics"]["ic"].rank_ic.isna().all()


def test_disabled_factors_do_not_reduce_coverage():
    frames = prices(20)
    config = FactorConfig(momentum_window=100, momentum_weight=0, low_volatility_weight=0)
    panel = factor_panel(frames, config)
    assert panel[panel.eligible].date.min() == frames["000000"].index[5]
    assert panel[panel.eligible].score.notna().all()


def test_factor_prefix_is_invariant_to_future_changes():
    frames = prices()
    prefix = {code: frame.iloc[:70] for code, frame in frames.items()}
    expected = factor_panel(prefix, fast_factors())
    changed = {code: frame.copy() for code, frame in frames.items()}
    for frame in changed.values():
        frame.iloc[70:, :4] *= 5
    actual = factor_panel(changed, fast_factors())
    actual = actual[actual.date <= expected.date.max()].reset_index(drop=True)
    assert_frame_equal(actual, expected)


def test_next_open_gap_execution_and_last_day_signal():
    frames = flat_prices()
    calendar = frames["000000"].index
    frames["000000"].loc[calendar[1]:, ["open", "close"]] = 20.0
    frames["000000"].loc[calendar[1]:, "high"] = 21.0
    frames["000000"].loc[calendar[1]:, "low"] = 19.0
    plans = {calendar[0]: {"000000": 1.0}, calendar[-1]: {}}
    result = _run_engine(frames, calendar, plans, no_costs())
    orders = result["orders"]
    assert len(orders) == 1
    assert orders.iloc[0]["date"] == calendar[1]
    assert orders.iloc[0]["signal_date"] == calendar[0]
    assert orders.iloc[0]["price"] == 20.0
    assert orders.iloc[0]["units"] == pytest.approx(50_000.0)
    np.testing.assert_allclose(result["equity"].equity, 1_000_000.0)


@pytest.mark.parametrize("blocked", ["missing", "volume", "one_price"])
def test_blocked_orders_expire_without_delayed_fill(blocked):
    frames = flat_prices()
    calendar = frames["000000"].index
    if blocked == "missing":
        frames["000000"] = frames["000000"].drop(calendar[1])
    elif blocked == "volume":
        frames["000000"].loc[calendar[1], "volume"] = 0
    else:
        frames["000000"].loc[calendar[1], ["open", "high", "low", "close"]] = 10.0
    result = _run_engine(frames, calendar, {calendar[0]: {"000000": 1}}, no_costs())
    assert result["orders"].status.tolist() == ["Blocked"]
    assert result["holdings"].empty
    assert (result["equity"].cash == 1_000_000).all()


def test_missing_held_bar_carries_past_close_and_never_uses_future():
    frames = flat_prices()
    calendar = frames["000000"].index
    frames["000000"] = frames["000000"].drop(calendar[2])
    frames["000000"].loc[calendar[3]:, ["open", "close"]] = 20
    frames["000000"].loc[calendar[3]:, "high"] = 21
    frames["000000"].loc[calendar[3]:, "low"] = 19
    result = _run_engine(frames, calendar, {calendar[0]: {"000000": 1}}, no_costs())
    row = result["equity"].set_index("date").loc[calendar[2]]
    assert row.equity == pytest.approx(1_000_000)
    assert row.stale_positions == 1


def test_frozen_sale_does_not_finance_buys_or_create_negative_cash():
    frames = flat_prices()
    calendar = frames["000000"].index
    frames["000000"].loc[calendar[3], "volume"] = 0
    plans = {calendar[0]: {"000000": 1}, calendar[2]: {"000001": 1}}
    result = _run_engine(frames, calendar, plans, no_costs())
    assert result["equity"].cash.min() >= 0
    frozen_day = result["orders"][result["orders"].date == calendar[3]]
    assert frozen_day[frozen_day.code == "000000"].status.tolist() == ["Blocked"]
    buys = frozen_day[(frozen_day.code == "000001") & (frozen_day.status == "Completed")]
    assert buys.notional.sum() < 0.0001


def test_commission_sell_tax_slippage_and_cash_reconciliation():
    frames = flat_prices()
    calendar = frames["000000"].index
    config = PortfolioConfig(cash_reserve=0, commission=0.001, sell_tax=0.002, slippage=0.01)
    result = _run_engine(frames, calendar, {calendar[0]: {"000000": 1}, calendar[2]: {}}, config)
    orders = result["orders"]
    assert orders.status.tolist() == ["Completed", "Completed"]
    assert orders.price.tolist() == [10.1, 9.9]
    buy, sell = orders.iloc[0], orders.iloc[1]
    assert buy.commission == pytest.approx(buy.notional * 0.001)
    assert sell.commission == pytest.approx(sell.notional * 0.003)
    expected = config.initial_cash - buy.notional - buy.commission + sell.notional - sell.commission
    assert result["equity"].equity.iloc[-1] == pytest.approx(expected)
    assert result["equity"].commission.sum() == pytest.approx(orders.commission.sum())
    assert result["equity"].slippage_cost.sum() == pytest.approx(orders.slippage_cost.sum())
    assert result["holdings"].date.max() < calendar[3]


def test_full_workflow_equity_and_cash_reconcile_daily():
    result = run_validation(prices(), fast_factors(), PortfolioConfig(top_n=2, rebalance_every=5))
    for account in ("strategy", "baseline"):
        book = result[account]
        cash = book["metrics"]["initial_cash"]
        orders = book["orders"]
        assert set(orders.status) == {"Completed"}
        for row in book["equity"].itertuples():
            trades = orders[orders.date == row.date]
            cash += trades.loc[trades.side == "sell", "notional"].sum()
            cash -= trades.loc[trades.side == "buy", "notional"].sum() + trades.commission.sum()
            value = book["holdings"].loc[book["holdings"].date == row.date, "value"].sum()
            assert row.cash == pytest.approx(cash, abs=1e-6)
            assert row.equity == pytest.approx(cash + value, abs=1e-6)
            assert row.cash >= -1e-6


def test_adjusted_price_scale_does_not_change_results():
    frames = prices()
    scaled = {code: frame.copy() for code, frame in frames.items()}
    for n, frame in enumerate(scaled.values(), 1):
        frame.loc[:, ["open", "high", "low", "close"]] *= n * 137
    config = PortfolioConfig(top_n=2, rebalance_every=5)
    a = run_validation(frames, fast_factors(), config)
    b = run_validation(scaled, fast_factors(), config)
    np.testing.assert_allclose(a["strategy"]["equity"].equity, b["strategy"]["equity"].equity, rtol=1e-10)
    assert_frame_equal(a["selections"][["date", "code", "rank"]], b["selections"][["date", "code", "rank"]])


def test_backtest_prefix_and_baseline_dates_are_causal():
    frames = prices()
    config = PortfolioConfig(top_n=2, rebalance_every=5)
    a = run_validation(frames, fast_factors(), config)
    b = run_validation({code: frame.iloc[:70] for code, frame in frames.items()}, fast_factors(), config)
    for account in ("strategy", "baseline"):
        actual = a[account]["equity"].iloc[:len(b[account]["equity"])].reset_index(drop=True)
        assert_frame_equal(actual, b[account]["equity"])
    assert a["strategy"]["equity"].date.equals(a["baseline"]["equity"].date)
    assert (a["strategy"]["orders"].date > a["strategy"]["orders"].signal_date).all()


def test_all_stocks_selected_matches_equal_weight_baseline():
    result = run_validation(prices(), fast_factors(), PortfolioConfig(top_n=4, min_universe=4))
    assert_frame_equal(result["strategy"]["equity"], result["baseline"]["equity"])
    assert result["comparison_metrics"]["relative_total_return"] == 0


def test_costs_reduce_flat_market_equity():
    frames = flat_prices(90)
    free = run_validation(frames, config=no_costs())
    cost = run_validation(frames)
    assert free["strategy"]["metrics"]["total_return"] == pytest.approx(0)
    assert cost["strategy"]["metrics"]["total_return"] < 0


def test_forward_label_uses_open_not_signal_close_and_end_truncates():
    frames = prices(60)
    panel = factor_panel(frames, fast_factors())
    dates = frames["000000"].index
    diagnostics = factor_diagnostics(frames, panel, [dates[20], dates[-1]], horizon=5)
    coverage = diagnostics["label_coverage"]
    assert coverage.iloc[0].labeled == 4
    assert coverage.iloc[-1].labeled == 0
    candidates = panel[panel.date == dates[20]].sort_values(["score", "code"])
    first_group = candidates.iloc[:2].code
    expected = np.mean([
        frames[code].open.iloc[26] / frames[code].open.iloc[21] - 1 for code in first_group
    ])
    group = diagnostics["groups"].query("group == 1").iloc[0]
    assert group.forward_return == pytest.approx(expected)
    result = run_validation(frames, fast_factors(), PortfolioConfig(end=str(dates[35].date()), rebalance_every=5))
    assert result["diagnostics"]["label_coverage"].iloc[-1].labeled == 0
    assert result["metadata"]["actual_end"] == str(dates[35].date())


def test_groups_do_not_rerank_after_missing_labels():
    frames = prices(60, 6)
    panel = factor_panel(frames, fast_factors())
    date = frames["000000"].index[20]
    ranked = panel[panel.date == date].sort_values(["score", "code"])
    worst = ranked.code.iloc[0]
    frames[worst].loc[frames[worst].index[26], "volume"] = 0
    diagnostic = factor_diagnostics(frames, panel, [date], 5)
    group = diagnostic["groups"].query("group == 1").iloc[0]
    assert group.candidates == 2
    assert group.labeled == 1


@pytest.mark.parametrize("kwargs", [
    {"top_n": 0}, {"top_n": 4}, {"rebalance_every": 0},
    {"initial_cash": float("nan")}, {"commission": -0.01},
    {"slippage": float("inf")}, {"start": "2025-01-01", "end": "2024-01-01"},
    {"cash_reserve": 1.0}, {"max_weight": 0.0},
])
def test_bad_portfolio_config_rejected(kwargs):
    with pytest.raises(ValueError):
        run_validation(prices(), config=PortfolioConfig(**kwargs))


@pytest.mark.parametrize("kwargs", [
    {"momentum_window": 5, "momentum_skip": 5}, {"volatility_window": 1},
    {"momentum_weight": -1}, {"momentum_weight": float("nan")},
    {"momentum_weight": 0, "reversal_weight": 0, "low_volatility_weight": 0},
])
def test_bad_factor_config_rejected(kwargs):
    with pytest.raises(ValueError):
        factor_panel(prices(), FactorConfig(**kwargs))


def test_insufficient_history_universe_and_inverted_ohlc():
    with pytest.raises(ValueError, match="warmup"):
        run_validation(prices(10))
    with pytest.raises(ValueError, match="at least"):
        run_validation(prices(stocks=2))
    with pytest.raises(ValueError, match="No historical"):
        run_validation({})
    frames = prices()
    frames["000000"].iloc[0, 1] = 0
    with pytest.raises(ValueError):
        normalize_prices(frames)


def test_duplicate_dates_rejected():
    frames = prices()
    frames["000000"] = pd.concat([frames["000000"], frames["000000"].iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate"):
        normalize_prices(frames)


def test_json_export_is_valid_reproducible_and_contains_audit_trail():
    result = run_validation(prices(), fast_factors())
    text = report_json(result)
    data = json.loads(text)
    assert text == report_json(result)
    assert len(data["metadata"]["fingerprint"]) == 64
    assert data["strategy"]["orders"]
    assert data["strategy"]["holdings"]
    assert data["selections"]
    assert data["diagnostics"]["ic_summary"]
    assert "NaN" not in text and "Infinity" not in text


def test_read_only_loader_selects_one_adjustment_and_preserves_db(tmp_path):
    path = tmp_path / "test.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE spot_cache (market TEXT, code TEXT, name TEXT)")
        conn.execute("""CREATE TABLE kline (
            market TEXT, code TEXT, date TEXT, open REAL, high REAL, low REAL,
            close REAL, volume REAL, adjust TEXT)""")
        for code, adjust, price in [("000001", "qfq", 10), ("000001", "hfq", 100), ("000002", "hfq", 50)]:
            conn.execute("INSERT INTO kline VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         ("A", code, "2020-01-01", price, price + 1, price - 1, price, 100, adjust))
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    data = load_cached_prices(db_path=path)
    assert len(cache_inventory(path)) == 3
    assert data.coverage.adjust.tolist() == ["qfq", "hfq"]
    assert data.prices["000001"].close.iloc[0] == 10
    assert len(data.prices["000001"]) == 1
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError, match="No adjusted"):
        load_cached_prices(["999999"], path)
