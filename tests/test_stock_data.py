from datetime import datetime
import subprocess
import time
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from core import data_loader as loader
from core import stock_history, stock_quotes


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "DB_PATH", str(tmp_path / "stocks.db"))
    loader._init_db()
    return loader.DB_PATH


def quote():
    return {
        "code": "688012", "name": "AMEC", "latest_price": 318.55, "change_pct": -1.92,
        "quote_time": "2026-09-30T15:00:00+08:00", "quote_kind": "quote",
        "source": "test", "price_adjust": "",
    }


def history(n=80):
    return pd.DataFrame({
        "date": pd.bdate_range("2026-01-05", periods=n).strftime("%Y-%m-%d"),
        "open": 100.0, "high": 102.0, "low": 98.0, "close": 101.0, "volume": 10000.0,
    })


def store_history(frame, adjust="qfq"):
    with loader._get_conn() as conn:
        conn.executemany(
            "INSERT INTO kline VALUES (?,?,?,?,?,?,?,?,?)",
            [("A", "688012", row.date, row.open, row.high, row.low, row.close, row.volume, adjust)
             for row in frame.itertuples()],
        )


def store_legacy():
    with loader._get_conn() as conn:
        conn.execute(
            "INSERT INTO spot_cache VALUES (?,?,?,?,?,?,?,?)",
            ("A", "688012", "AMEC", "zhongweigongsi", "zwgs", 375.2, -4.527, 1784791771.6858373),
        )
        conn.execute(
            "INSERT INTO realtime_quote_cache VALUES (?,?,?,?,?)",
            ("A", "688012", 375.2, -4.53, time.time()),
        )


def eastmoney_payload(**changes):
    data = {
        "f43": 318.55, "f57": "688012", "f58": "AMEC", "f60": 324.78,
        "f86": datetime(2026, 9, 30, 15, tzinfo=stock_quotes.CHINA_TZ).timestamp(),
    }
    data.update(changes)
    return {"rc": 0, "data": data}


def sina_text():
    fields = ["0"] * 33
    fields[0:4] = ["AMEC", "326.98", "324.78", "318.55"]
    fields[30:32] = ["2026-09-30", "15:00:00"]
    return 'var hq_str_sh688012="' + ",".join(fields) + '";'


def test_quote_parsers_use_unadjusted_price_and_provider_time():
    first = stock_quotes.parse_eastmoney(eastmoney_payload(), "688012")
    second = stock_quotes.parse_sina(sina_text(), "688012")
    for result in (first, second):
        assert result["latest_price"] == 318.55
        assert result["change_pct"] == -1.92
        assert result["quote_time"] == "2026-09-30T15:00:00+08:00"
        assert result["quote_kind"] == "quote"
        assert result["price_adjust"] == ""
        assert "fetched_at" not in result


@pytest.mark.parametrize("changes", [
    {"f57": "600519"}, {"f43": 0}, {"f43": float("nan")}, {"f43": "-"},
    {"f60": 0}, {"f86": 0}, {"f86": 99999999999},
])
def test_eastmoney_rejects_invalid_or_wrong_stock(changes):
    with pytest.raises((ValueError, OverflowError, OSError)):
        stock_quotes.parse_eastmoney(eastmoney_payload(**changes), "688012")


@pytest.mark.parametrize("text", [
    'var hq_str_sh688012="";', 'var hq_str_sh600519="bad";',
    sina_text().replace("318.55", "0"), sina_text().replace("2026-09-30", "invalid"),
])
def test_sina_rejects_incomplete_or_invalid_quotes(text):
    with pytest.raises(ValueError):
        stock_quotes.parse_sina(text, "688012")


def test_quote_fetch_uses_explicit_timeout_and_sina_fallback(monkeypatch):
    response = Mock(content=sina_text().encode("gbk"))
    request = Mock(side_effect=[requests.ConnectionError("offline"), response])
    monkeypatch.setattr(stock_quotes.requests, "get", request)
    result = stock_quotes.fetch_a_quote("688012")
    assert result["source"] == "Sina"
    assert request.call_args_list[0].kwargs["params"]["fltt"] == "2"
    assert request.call_args_list[0].kwargs["params"]["secid"] == "1.688012"
    assert all(call.kwargs["timeout"] == 8 for call in request.call_args_list)


@pytest.mark.parametrize(("code", "expected"), [
    ("688012", "sh688012"), ("300750", "sz300750"), ("920001", "bj920001"),
    ("830001", "bj830001"),
])
def test_exchange_prefix(code, expected):
    assert stock_quotes.sina_symbol(code) == expected


def test_fresh_quote_ignores_fake_legacy_realtime_cache(database, monkeypatch):
    store_legacy()
    fetch = Mock(return_value=quote())
    monkeypatch.setattr(loader, "fetch_a_quote", fetch)
    first = loader.get_realtime_quote_fresh("sh688012", "A")
    assert first["latest_price"] == 318.55
    assert first["cache_status"] == "network"
    second = loader.get_realtime_quote("688012", "A")
    assert second["cache_status"] == "fresh_cache"
    assert second["quote_time"] == first["quote_time"]
    fetch.assert_called_once_with("688012")
    loader.get_realtime_quote_fresh("688012", "A", force_refresh=True)
    assert fetch.call_count == 2


def test_quote_expiry_refreshes_instead_of_returning_old_price(database, monkeypatch):
    fetch = Mock(return_value=quote())
    monkeypatch.setattr(loader, "fetch_a_quote", fetch)
    loader.get_realtime_quote_fresh("688012", "A")
    with loader._get_conn() as conn:
        conn.execute("UPDATE quote_snapshots SET fetched_at=?", (time.time() - 120,))
    result = loader.get_realtime_quote_fresh("688012", "A")
    assert result["cache_status"] == "network"
    assert fetch.call_count == 2


def test_quote_failure_preserves_original_snapshot_and_timestamp(database, monkeypatch):
    store_legacy()
    monkeypatch.setattr(loader, "fetch_a_quote", Mock(return_value=quote()))
    first = loader.get_realtime_quote_fresh("688012", "A")
    with loader._get_conn() as conn:
        saved = conn.execute("SELECT * FROM quote_snapshots").fetchall()
    monkeypatch.setattr(loader, "fetch_a_quote", Mock(side_effect=RuntimeError("offline")))
    failed = loader.get_realtime_quote_fresh("688012", "A", force_refresh=True)
    assert failed["latest_price"] == first["latest_price"]
    assert failed["quote_time"] == first["quote_time"]
    assert failed["fetched_at"] == first["fetched_at"]
    assert failed["cache_status"] == "fallback_cache"
    assert failed["warning"] == "offline"
    with loader._get_conn() as conn:
        assert conn.execute("SELECT * FROM quote_snapshots").fetchall() == saved


def test_legacy_fallback_never_gets_a_manufactured_quote_time(database, monkeypatch):
    store_legacy()
    monkeypatch.setattr(loader, "fetch_a_quote", Mock(side_effect=RuntimeError("offline")))
    failed = loader.get_realtime_quote_fresh("688012", "A")
    assert failed["latest_price"] == 375.2
    assert failed["quote_time"] is None
    assert failed["quote_kind"] == "unknown"
    assert failed["cache_status"] == "fallback_cache"
    assert failed["fetched_at"] == 1784791771.6858373
    missing = loader.get_realtime_quote_fresh("600519", "A")
    assert missing["cache_status"] == "unavailable"
    assert missing.get("latest_price") is None


def test_older_provider_quote_does_not_replace_newer_snapshot(database, monkeypatch):
    monkeypatch.setattr(loader, "fetch_a_quote", Mock(return_value=quote()))
    first = loader.get_realtime_quote_fresh("688012", "A")
    monkeypatch.setattr(loader, "fetch_a_quote", Mock(return_value={
        **quote(), "quote_time": "2026-09-29T15:00:00+08:00",
    }))
    second = loader.get_realtime_quote_fresh("688012", "A", force_refresh=True)
    assert second["cache_status"] == "fallback_cache"
    assert second["quote_time"] == first["quote_time"]


def test_non_a_quote_is_explicitly_daily_close(database, monkeypatch):
    frame = history(2)
    frame.loc[1, "close"] = 102
    monkeypatch.setattr(loader, "fetch_history", Mock(return_value=(frame, {"source": "Sina"})))
    result = loader.get_realtime_quote_fresh("AAPL", "US")
    assert result["quote_kind"] == "daily_close"
    assert result["quote_time"] == frame.date.iloc[-1]
    assert result["latest_price"] == 102
    assert result["change_pct"] == round((102 / 101 - 1) * 100, 2)


def test_bulk_quote_updates_keep_index_and_clear_old_change(monkeypatch):
    monkeypatch.setattr(loader, "get_realtime_quote_fresh", Mock(return_value={
        **quote(), "change_pct": None, "cache_status": "network",
    }))
    original = pd.DataFrame({"code": ["688012"], "latest_price": [375.2], "change_pct": [-4.527]}, index=[7])
    result = loader.refresh_realtime_quotes(original, "A")
    assert result.index.tolist() == [7]
    assert result.loc[7, "latest_price"] == 318.55
    assert pd.isna(result.loc[7, "change_pct"])
    assert result.loc[7, "quote_time"] == quote()["quote_time"]
    assert original.loc[7, "latest_price"] == 375.2


def test_search_uses_existing_directory_without_full_market_fetch(database, monkeypatch):
    store_legacy()
    fetch = Mock(side_effect=AssertionError("Must not refresh the whole market"))
    monkeypatch.setattr(loader, "fetch_spot", fetch)
    assert loader.search_stocks("zwgs", "A").code.tolist() == ["688012"]
    monkeypatch.setattr(loader, "fetch_a_quote", Mock(return_value=quote()))
    assert loader.search_stocks("sh688012", "A").latest_price.iloc[0] == 318.55
    fetch.assert_not_called()


def test_sixty_rows_do_not_disable_history_refresh(database, monkeypatch):
    store_history(history(80))
    fetch = Mock(return_value=(history(81), {"source": "Sina", "volume_unit": "shares"}))
    monkeypatch.setattr(loader, "fetch_history", fetch)
    result = loader.get_kline("688012", "A", "20260101", "20260930", "qfq")
    assert len(result) == 81
    assert result.attrs["cache_status"] == "network"
    cached = loader.get_kline("688012", "A", "20260101", "20260930", "qfq")
    assert cached.attrs["cache_status"] == "fresh_cache"
    fetch.assert_called_once()
    loader.get_kline("688012", "A", "20260101", "20260930", "qfq", force_refresh=True)
    assert fetch.call_count == 2


def test_history_refreshes_expired_or_extended_request(database, monkeypatch):
    fetch = Mock(return_value=(history(80), {"source": "Sina", "volume_unit": "shares"}))
    monkeypatch.setattr(loader, "fetch_history", fetch)
    loader.get_kline("688012", "A", "20260101", "20260929", "qfq")
    loader.get_kline("688012", "A", "20260101", "20260930", "qfq")
    assert fetch.call_count == 2
    with loader._get_conn() as conn:
        conn.execute("UPDATE kline_refresh SET fetched_at=?", (time.time() - 301,))
    loader.get_kline("688012", "A", "20260101", "20260930", "qfq")
    assert fetch.call_count == 3


def test_history_does_not_invent_today_from_quote_or_daily_cache(database, monkeypatch):
    frame = history(80)
    fetch = Mock(return_value=(frame, {"source": "Sina", "volume_unit": "shares"}))
    monkeypatch.setattr(loader, "fetch_history", fetch)
    result = loader.get_kline("688012", "A", "20260101", "20260930", "qfq")
    assert result.date.iloc[-1] == frame.date.iloc[-1]
    assert "2026-09-30" not in result.date.tolist()


def test_history_refresh_covers_whole_saved_adjusted_span(database, monkeypatch):
    original = history(80)
    store_history(original)
    revised = original.copy()
    revised.loc[:, ["open", "high", "low", "close"]] *= 0.9
    fetch = Mock(return_value=(revised, {"source": "Sina", "volume_unit": "shares"}))
    monkeypatch.setattr(loader, "fetch_history", fetch)
    start, end = original.date.iloc[60], original.date.iloc[70]
    result = loader.get_kline("sh688012", "A", start, end, "qfq")
    fetch.assert_called_once_with("688012", "A", original.date.iloc[0], original.date.iloc[-1], "qfq")
    assert len(result) == 11
    assert result.close.iloc[0] == pytest.approx(90.9)
    with loader._get_conn() as conn:
        saved = pd.read_sql("SELECT * FROM kline ORDER BY date", conn)
    assert len(saved) == 80
    assert saved.close.tolist() == pytest.approx([90.9] * 80)


@pytest.mark.parametrize("failure", ["network", "partial", "empty"])
def test_history_failure_retains_cache_without_timestamp_relabel(database, monkeypatch, failure):
    original = history(80)
    store_history(original)
    if failure == "network":
        fetch = Mock(side_effect=RuntimeError("offline"))
    else:
        fresh = original.iloc[1:] if failure == "partial" else original.iloc[:0]
        fetch = Mock(return_value=(fresh, {"source": "test", "volume_unit": "shares"}))
    monkeypatch.setattr(loader, "fetch_history", fetch)
    result = loader.get_kline("688012", "A", "20260101", "20260930", "qfq")
    pd.testing.assert_frame_equal(result, original)
    assert result.attrs["cache_status"] == "fallback_cache"
    assert result.attrs["warning"]
    assert result.attrs["fetched_at"] is None
    with loader._get_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM kline_refresh").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM kline").fetchone()[0] == 80


def test_history_failure_without_cache_is_visible(database, monkeypatch):
    monkeypatch.setattr(loader, "fetch_history", Mock(side_effect=RuntimeError("offline")))
    with pytest.raises(RuntimeError, match="offline"):
        loader.get_kline("688012", "A", "20260101", "20260930", "")


def test_history_worker_has_whole_process_deadline(monkeypatch):
    run = Mock(side_effect=subprocess.TimeoutExpired("worker", 35))
    monkeypatch.setattr(stock_history.subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        stock_history.fetch_history("688012", "A", "2026-01-01", "2026-09-30", "")
    assert run.call_args.kwargs["timeout"] == 35
    assert run.call_args.args[0][-1] == ""


def test_history_primary_volume_is_normalized_to_shares(monkeypatch):
    import akshare as ak

    frame = history(2)
    monkeypatch.setattr(ak, "stock_zh_a_hist", lambda **kwargs: frame)
    result = stock_history._fetch_snapshot("688012", "A", "2026-01-01", "2026-09-30", "qfq")
    assert result["volume_unit"] == "shares"
    assert result["observations"][0]["volume"] == 1000000


def test_history_fallback_volume_is_already_shares(monkeypatch):
    import akshare as ak

    monkeypatch.setattr(ak, "stock_zh_a_hist", Mock(side_effect=RuntimeError("offline")))
    monkeypatch.setattr(ak, "stock_zh_a_daily", lambda **kwargs: history(2))
    result = stock_history._fetch_snapshot("688012", "A", "2026-01-01", "2026-09-30", "qfq")
    assert result["observations"][0]["volume"] == 10000
