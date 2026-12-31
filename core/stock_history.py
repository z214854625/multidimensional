"""Bound AkShare history calls, including endpoints without request timeouts."""

from contextlib import redirect_stdout
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from core.stock_quotes import sina_symbol


COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def normalize_history(frame, start, end):
    frame = frame.rename(columns={
        "\u65e5\u671f": "date", "\u5f00\u76d8": "open", "\u6536\u76d8": "close",
        "\u6700\u9ad8": "high", "\u6700\u4f4e": "low", "\u6210\u4ea4\u91cf": "volume",
    })
    frame = frame[COLUMNS].copy()
    frame["date"] = pd.to_datetime(frame.date, errors="raise").dt.strftime("%Y-%m-%d")
    if frame.date.isna().any() or frame.date.duplicated().any():
        raise ValueError("Missing or duplicate history dates")
    frame = frame[frame.date.between(start, end)].sort_values("date").reset_index(drop=True)
    if frame.empty:
        raise ValueError("No daily bars in the requested range")
    for column in COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    if not np.isfinite(frame[COLUMNS[1:]]).all().all():
        raise ValueError("Non-finite OHLCV data")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any() or (frame.volume < 0).any():
        raise ValueError("Invalid OHLCV data")
    if (
        (frame.high < frame[["open", "close", "low"]].max(axis=1) - 1e-8).any()
        or (frame.low > frame[["open", "close", "high"]].min(axis=1) + 1e-8).any()
    ):
        raise ValueError("Inconsistent OHLC data")
    return frame


def _fetch_snapshot(symbol, market, start, end, adjust):
    import akshare as ak

    primary = {"A": ak.stock_zh_a_hist, "HK": ak.stock_hk_hist, "US": ak.stock_us_hist}[market]
    fallback = {"A": ak.stock_zh_a_daily, "HK": ak.stock_hk_daily, "US": ak.stock_us_daily}[market]
    candidates = [symbol]
    if market == "US" and "." not in symbol:
        candidates = [f"105.{symbol.upper()}", f"106.{symbol.upper()}", symbol.upper()]
    calls = [
        (primary, {
            "symbol": code, "period": "daily", "start_date": start.replace("-", ""),
            "end_date": end.replace("-", ""), "adjust": adjust,
        }, "Eastmoney") for code in candidates
    ]
    if market == "A":
        calls.append((fallback, {
            "symbol": sina_symbol(symbol), "start_date": start.replace("-", ""),
            "end_date": end.replace("-", ""), "adjust": adjust,
        }, "Sina"))
    else:
        # Sina's US daily endpoint expects the ticker, not Eastmoney's exchange id.
        fallback_symbol = symbol.split(".", 1)[-1] if market == "US" else symbol
        calls.append((fallback, {"symbol": fallback_symbol, "adjust": adjust}, "Sina"))
    errors = []
    for function, kwargs, source in calls:
        try:
            if "timeout" in inspect.signature(function).parameters:
                kwargs["timeout"] = 8
            with redirect_stdout(sys.stderr):
                frame = normalize_history(function(**kwargs), start, end)
            # Keep A-share volume in shares across source switches.
            if market == "A" and source == "Eastmoney":
                frame["volume"] *= 100
            return {
                "source": source + "/" + function.__name__,
                "volume_unit": "shares" if market == "A" else "provider_native",
                "observations": frame.to_dict("records"),
            }
        except Exception as exc:
            errors.append(f"{source}: {exc}")
    raise RuntimeError("; ".join(errors))


def fetch_history(symbol, market, start, end, adjust, timeout=35):
    try:
        result = subprocess.run(
            [sys.executable, "-m", "core.stock_history", symbol, market, start, end, adjust],
            cwd=str(Path(__file__).resolve().parents[1]), timeout=timeout,
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError((exc.stderr or str(exc))[-1200:]) from exc
    snapshot = json.loads(result.stdout)
    frame = normalize_history(pd.DataFrame(snapshot["observations"]), start, end)
    return frame, {"source": snapshot["source"], "volume_unit": snapshot["volume_unit"]}


if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit("Usage: python -m core.stock_history SYMBOL MARKET START END ADJUST")
    print(json.dumps(_fetch_snapshot(*sys.argv[1:]), allow_nan=False, ensure_ascii=True))
