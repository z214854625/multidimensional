"""Read-only, reproducible OHLCV inputs for portfolio research."""

from dataclasses import dataclass
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "stocks.db"
OHLCV = ["open", "high", "low", "close", "volume"]


@dataclass
class ResearchData:
    prices: dict[str, pd.DataFrame]
    coverage: pd.DataFrame
    fingerprint: str


def _connect(db_path):
    path = Path(db_path).resolve()
    if not path.is_file():
        raise ValueError(f"Historical cache not found: {path}")
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def _inventory(conn):
    return pd.read_sql_query(
        """
            SELECT k.code, COALESCE(s.name, k.code) AS name, k.adjust,
                   COUNT(*) AS rows, MIN(k.date) AS first_date,
                   MAX(k.date) AS last_date
            FROM kline k LEFT JOIN spot_cache s
                ON k.market = s.market AND k.code = s.code
            WHERE k.market = 'A' AND k.adjust IN ('qfq', 'hfq')
            GROUP BY k.code, k.adjust ORDER BY k.code, k.adjust
        """,
        conn,
    )


def cache_inventory(db_path=DEFAULT_DB) -> pd.DataFrame:
    """One row per code/adjustment; current spot names are display-only."""
    with closing(_connect(db_path)) as conn:
        return _inventory(conn)


def normalize_prices(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    if not prices:
        raise ValueError("No historical prices supplied.")
    result = {}
    for code, source in sorted(prices.items()):
        frame = source.copy()
        if "date" in frame:
            frame = frame.set_index("date")
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).normalize()
        frame.index.name = "date"
        if frame.index.has_duplicates or frame.index.hasnans:
            raise ValueError(f"{code}: duplicate or invalid dates.")
        if frame.empty or not set(OHLCV).issubset(frame.columns):
            raise ValueError(f"{code}: missing OHLCV data.")
        frame = frame[OHLCV].astype(float).sort_index()
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"{code}: non-finite OHLCV data.")
        if (frame[OHLCV[:4]] <= 0).any().any() or (frame.volume < 0).any():
            raise ValueError(f"{code}: invalid price or volume.")
        if (
            (frame.high < frame[["open", "close", "low"]].max(axis=1))
            | (frame.low > frame[["open", "close", "high"]].min(axis=1))
        ).any():
            raise ValueError(f"{code}: inconsistent OHLC range.")
        result[str(code)] = frame
    return result


def price_fingerprint(prices: dict[str, pd.DataFrame]) -> str:
    digest = hashlib.sha256()
    for code, frame in sorted(prices.items()):
        digest.update(code.encode("utf-8"))
        digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    return digest.hexdigest()


def load_cached_prices(codes=None, db_path=DEFAULT_DB) -> ResearchData:
    frames, rows = {}, []
    with closing(_connect(db_path)) as conn:
        # Freeze one read snapshot even if the running app refreshes the cache.
        conn.execute("BEGIN")
        inventory = _inventory(conn)
        available = set(inventory.code)
        selected = sorted(available if codes is None else set(codes))
        if not selected:
            raise ValueError("Select at least one cached A-share stock.")
        if set(selected) - available:
            raise ValueError(f"No adjusted historical data for: {sorted(set(selected) - available)}")
        for code in selected:
            choices = inventory[inventory.code == code]
            preferred = choices[choices.adjust == "qfq"]
            row = (preferred if not preferred.empty else choices).iloc[0]
            frames[code] = pd.read_sql_query(
                """SELECT date, open, high, low, close, volume FROM kline
                   WHERE market = 'A' AND code = ? AND adjust = ? ORDER BY date""",
                conn,
                params=(code, row.adjust),
            )
            rows.append(row.to_dict())
    prices = normalize_prices(frames)
    return ResearchData(prices, pd.DataFrame(rows), price_fingerprint(prices))
