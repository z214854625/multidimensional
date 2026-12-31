import numpy as np
import pandas as pd
import pytest

from core import trend_scorer as scorer
from core.strategies import (
    MaCrossStrategy, MacdStrategy, RsiStrategy,
    BollingerBreakStrategy, DualMaFilterStrategy,
)


def prices(n=180, mode="wave"):
    if mode == "up":
        close = np.linspace(100, 200, n)
    elif mode == "down":
        close = np.linspace(200, 100, n)
    elif mode == "flat":
        close = np.full(n, 100.0)
    else:
        close = 120 + np.arange(n) * 0.1 + 20 * np.sin(np.arange(n) / 8)
    return pd.DataFrame({
        "date": pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d"),
        "open": close, "high": close + 1, "low": close - 1, "close": close,
        "volume": 10000.0,
    })


@pytest.mark.parametrize(("mode", "structure"), [
    ("up", "多头排列"), ("down", "空头排列"), ("flat", "均线交织"),
])
def test_no_new_signal_does_not_erase_price_trend(mode, structure):
    result = scorer.score_trend(prices(mode=mode))
    assert result["score"] == 0
    assert result["verdict"] == "无新触发"
    assert result["ma_structure"] == structure
    assert result["status"] == "ok"
    assert result["max_score"] == pytest.approx(4.7)
    assert result["valid_strategies"] == 5


def test_historical_scores_match_original_strategies_without_changing_rules():
    frame = prices()
    result = scorer.score_trend(frame)
    strategies = [
        (MaCrossStrategy(), 1.0), (MacdStrategy(), 1.0), (RsiStrategy(), 0.8),
        (BollingerBreakStrategy(), 0.7), (DualMaFilterStrategy(), 1.2),
    ]
    for n in (60, 61, 80, 120, 180):
        expected = round(sum(strategy.latest_signal(frame.iloc[:n]) * weight for strategy, weight in strategies), 2)
        assert result["history"].score.iloc[n - 1] == pytest.approx(expected)
    assert result["score"] == result["history"].score.iloc[-1]
    assert result["history"].score.iloc[:59].isna().all()
    assert result["history"].score.iloc[59:].notna().all()
    assert result["score"] == pytest.approx(sum(row["contribution"] for row in result["breakdown"]))


def test_history_is_causal_and_input_is_not_mutated():
    frame = prices()
    original = frame.copy(deep=True)
    full = scorer.score_trend(frame)
    prefix = scorer.score_trend(frame.iloc[:120])
    pd.testing.assert_frame_equal(full["history"].iloc[:120], prefix["history"])
    pd.testing.assert_frame_equal(frame, original)


def test_ma_warmup_uses_full_history_before_display_window():
    frame = prices()
    result = scorer.score_trend(frame)
    tail = result["history"].tail(60)
    assert tail.ma60.notna().all()
    assert tail.ma60.iloc[0] == pytest.approx(frame.close.iloc[61:121].mean())


@pytest.mark.parametrize("n", [0, 1, 20, 59])
def test_short_history_still_returns_price_series_but_not_fake_zero_score(n):
    frame = prices(n)
    result = scorer.score_trend(frame)
    assert len(result["history"]) == n
    assert result["score"] is None
    assert result["status"] == "insufficient"
    assert result["history"].score.isna().all()
    assert result["breakdown"] == []


def test_sixty_bars_are_enough_for_first_score():
    result = scorer.score_trend(prices(60))
    assert result["status"] == "ok"
    assert result["history"].score.notna().sum() == 1


def test_recent_signal_dates_match_the_original_event_series():
    frame = prices()
    result = scorer.score_trend(frame)
    strategy = MaCrossStrategy()
    events = strategy.generate_signals(frame)["signal"].iloc[59:]
    last_index = events[events.ne(0)].index[-1]
    row = result["breakdown"][0]
    assert row["last_signal_date"] == frame.date.iloc[last_index]
    assert row["last_signal"] == events.loc[last_index]
    assert row["last_signal_date"] <= frame.date.iloc[-1]


def test_failed_strategy_is_not_a_neutral_vote(monkeypatch):
    def fail(self, frame):
        raise ValueError("test calculation failure")

    monkeypatch.setattr(scorer.MacdStrategy, "generate_signals", fail)
    result = scorer.score_trend(prices())
    assert result["score"] is None
    assert result["status"] == "partial"
    assert result["valid_strategies"] == 4
    assert result["history"].score.isna().all()
    assert result["history"].ma60.notna().any()
    row = result["breakdown"][1]
    assert row["status"] == "error"
    assert row["vote"] is None
    assert row["contribution"] is None
    assert "test calculation failure" in result["warnings"][0]


def test_dates_sorted_and_index_normalized_before_scoring():
    frame = prices()
    expected = scorer.score_trend(frame)
    shuffled = scorer.score_trend(frame.sample(frac=1, random_state=3))
    pd.testing.assert_frame_equal(expected["history"], shuffled["history"])
    assert expected["score"] == shuffled["score"]


@pytest.mark.parametrize("invalid", ["duplicate_date", "missing_close", "negative_close"])
def test_invalid_price_history_is_visible(invalid):
    frame = prices()
    if invalid == "duplicate_date":
        frame.loc[1, "date"] = frame.loc[0, "date"]
    elif invalid == "missing_close":
        frame.loc[1, "close"] = np.nan
    else:
        frame.loc[1, "close"] = -1
    with pytest.raises(ValueError):
        scorer.score_trend(frame)
