"""Independent price-index references; never change portfolio execution."""

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


BENCHMARKS = {
    "csi300": {"name": "CSI 300", "symbol": "sh000300", "code": "000300"},
    "csi500": {"name": "CSI 500", "symbol": "sh000905", "code": "000905"},
}
DEFAULT_INDEX_CACHE = Path(__file__).resolve().parents[1] / "data" / "index_benchmarks"
SOURCE = "Sina via akshare.stock_zh_index_daily"
CACHE_TTL_SECONDS = 86400


def normalize_index(frame):
    if not isinstance(frame, pd.DataFrame) or not {"date", "close"} <= set(frame.columns):
        raise ValueError("Index history must contain date and close.")
    result = frame[["date", "close"]].copy()
    result["date"] = pd.to_datetime(result.date, errors="raise")
    if (
        result.empty or result.date.isna().any() or result.date.dt.tz is not None
        or not result.date.eq(result.date.dt.normalize()).all()
    ):
        raise ValueError("Index history must contain nonempty, timezone-free daily dates.")
    if result.date.duplicated().any():
        raise ValueError("Index history has duplicate dates.")
    result["close"] = pd.to_numeric(result.close, errors="raise").astype(float)
    if not np.isfinite(result.close).all() or (result.close <= 0).any():
        raise ValueError("Index closes must be finite and positive.")
    return result.sort_values("date").reset_index(drop=True)


def _records(frame):
    return [{"date": row.date.strftime("%Y-%m-%d"), "close": float(row.close)}
            for row in frame.itertuples()]


def _fingerprint(records):
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _fetch_snapshot(key):
    # Run in a bounded child process: this AkShare endpoint has no timeout argument.
    import akshare as ak

    spec = BENCHMARKS[key]
    frame = normalize_index(ak.stock_zh_index_daily(symbol=spec["symbol"]))
    records = _records(frame)
    return {
        "schema_version": 1, "symbol": spec["symbol"], "source": SOURCE,
        "akshare_version": ak.__version__,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "fingerprint": _fingerprint(records), "observations": records,
    }


def _fetch_online(key, timeout=35):
    completed = subprocess.run(
        [sys.executable, "-m", "core.market_benchmarks", "--fetch", key],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, check=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    return json.loads(completed.stdout)


def _validate_snapshot(snapshot, key):
    if not isinstance(snapshot, dict):
        raise ValueError("Index snapshot must be an object.")
    if (
        snapshot.get("schema_version") != 1
        or snapshot.get("symbol") != BENCHMARKS[key]["symbol"]
        or snapshot.get("source") != SOURCE
        or not isinstance(snapshot.get("akshare_version"), str)
    ):
        raise ValueError("Index cache identity/source mismatch.")
    fetched = datetime.fromisoformat(snapshot["retrieved_at"])
    if fetched.tzinfo is None:
        raise ValueError("Index retrieval timestamp must include its timezone.")
    frame = normalize_index(pd.DataFrame(snapshot["observations"]))
    if snapshot.get("fingerprint") != _fingerprint(_records(frame)):
        raise ValueError("Index snapshot checksum mismatch.")
    return frame, fetched


def _write_cache(path, snapshot):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(snapshot, handle, ensure_ascii=True, allow_nan=False)
        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def load_saved_index_history(key, cache_dir=DEFAULT_INDEX_CACHE):
    """Read a verified research snapshot without refreshing or writing anything."""
    if key not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {key}")
    snapshot = json.loads((Path(cache_dir) / f"{key}.json").read_text(encoding="utf-8"))
    frame, _ = _validate_snapshot(snapshot, key)
    return frame, {
        **{k: v for k, v in snapshot.items() if k != "observations"},
        "cache_status": "offline_snapshot", "warnings": [],
    }


def load_index_history(key, start, end, cache_dir=DEFAULT_INDEX_CACHE, refresh=False):
    """Return validated data and provenance, disclosing any offline fallback."""
    if key not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {key}")
    path = Path(cache_dir) / f"{key}.json"
    cached = None
    notices = []
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        cached_frame, fetched = _validate_snapshot(cached, key)
    except FileNotFoundError:
        cached = None
    except (ValueError, TypeError, KeyError, OSError) as exc:
        cached = None
        notices.append(f"Ignored invalid cache: {exc}")
    now = datetime.now(timezone.utc)
    if cached is not None:
        age = (now - fetched).total_seconds()
        covers = cached_frame.date.min() <= pd.Timestamp(start) and cached_frame.date.max() >= pd.Timestamp(end)
        if not refresh and covers and 0 <= age < CACHE_TTL_SECONDS:
            return cached_frame, {
                **{k: v for k, v in cached.items() if k != "observations"},
                "cache_status": "fresh_cache", "warnings": notices,
            }
    try:
        snapshot = _fetch_online(key)
        frame, _ = _validate_snapshot(snapshot, key)
    except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            detail = (exc.stderr or str(exc))[-1200:]
        else:
            detail = str(exc)
        if cached is None:
            raise RuntimeError(f"Index fetch failed: {detail}") from exc
        snapshot, frame = cached, cached_frame
        status = "fallback_cache"
        notices.append(f"Online fetch failed; using saved snapshot: {detail}")
    else:
        status = "network"
        try:
            _write_cache(path, snapshot)
        except OSError as exc:
            notices.append(f"Index cache was not saved: {exc}")
    return frame, {
        **{k: v for k, v in snapshot.items() if k != "observations"},
        "cache_status": status, "warnings": notices,
    }


def compare_index(strategy_curve, history):
    """Require identical observed dates; no filling or silent window shortening."""
    frame = normalize_index(history)
    dates = pd.DatetimeIndex(strategy_curve.date)
    if len(dates) < 2 or dates.has_duplicates or not dates.is_monotonic_increasing or dates.hasnans:
        raise ValueError("Comparison requires at least two unique, increasing valuation dates.")
    window = frame[frame.date.between(dates[0], dates[-1])].copy()
    observed = pd.DatetimeIndex(window.date)
    missing = dates.difference(observed)
    extra = observed.difference(dates)
    coverage = {
        "expected_sessions": len(dates), "observed_sessions": len(dates.intersection(observed)),
        "missing_sessions": len(missing), "extra_index_sessions": len(extra),
        "missing_dates": [str(day.date()) for day in missing],
        "extra_index_dates": [str(day.date()) for day in extra],
        "first_available": str(frame.date.min().date()), "last_available": str(frame.date.max().date()),
        "comparison_start": str(dates[0].date()), "comparison_end": str(dates[-1].date()),
    }
    result = {"coverage": coverage, "observations": window, "metrics": None}
    if len(missing) or len(extra):
        return {
            **result, "status": "unavailable",
            "error": f"Calendar mismatch: {len(missing)} missing index dates, {len(extra)} extra index dates.",
        }
    curve = strategy_curve[["date", "nav", "daily_return"]].rename(
        columns={"nav": "nav_strategy", "daily_return": "daily_return_strategy"},
    ).merge(window, on="date", validate="one_to_one")
    curve["nav"] = curve.close / curve.close.iloc[0]
    curve["daily_return"] = curve.nav.pct_change(fill_method=None).fillna(0.0)
    curve["drawdown"] = curve.nav / curve.nav.cummax() - 1
    curve["relative_nav"] = curve.nav_strategy / curve.nav
    curve["excess_daily_return"] = curve.daily_return_strategy - curve.daily_return
    returns = curve.daily_return.iloc[1:]
    active = curve.excess_daily_return.iloc[1:]
    std, active_std = returns.std(ddof=1), active.std(ddof=1)
    total = float(curve.nav.iloc[-1] - 1)
    metrics = {
        "total_return": total, "annual_return": (1 + total) ** (252 / len(returns)) - 1,
        "max_drawdown": float(curve.drawdown.min()),
        "sharpe_zero_rf": float(returns.mean() / std * math.sqrt(252)) if std > 0 else None,
        "total_return_difference": float(curve.nav_strategy.iloc[-1] - 1 - total),
        "relative_total_return": float(curve.relative_nav.iloc[-1] - 1),
        "information_ratio": float(active.mean() / active_std * math.sqrt(252)) if active_std > 0 else None,
    }
    yearly = []
    for year, group in curve.groupby(curve.date.dt.year):
        sr = float((1 + group.daily_return_strategy).prod() - 1)
        br = float((1 + group.daily_return).prod() - 1)
        yearly.append({
            "year": int(year), "sessions": len(group), "strategy_return": sr,
            "benchmark_return": br, "return_difference": sr - br,
        })
    return {**result, "status": "ok", "metrics": metrics, "curve": curve, "yearly": pd.DataFrame(yearly)}


def add_market_benchmarks(result, primary="csi300", enabled=True, cache_dir=DEFAULT_INDEX_CACHE, refresh=False):
    if primary not in BENCHMARKS:
        raise ValueError(f"Unknown primary benchmark: {primary}")
    result = {**result, "metadata": {**result["metadata"], "schema_version": 2}}
    result["metadata"]["benchmark_policy"] = {
        "selection_control": "same_pool_equal_weight",
        "primary_market_reference": primary,
        "secondary_market_reference": "csi500" if primary == "csi300" else "csi300",
        "market_references_enabled": enabled,
        "return_type": "price", "currency": "CNY",
        "alignment": "Exact observed portfolio dates; no fill or truncated-window comparison.",
        "normalization": "Close / close on the first portfolio valuation date; first return is zero.",
        "costs": "Index reference has no trading costs, cash reserve, or fund tracking error.",
        "dividends": "Price index excludes dividend reinvestment; adjusted stocks are not dividend-matched.",
        "interpretation": "Return differences are descriptive, not risk-adjusted alpha or proof of stock-selection skill.",
    }
    references = {}
    for key, spec in BENCHMARKS.items():
        reference = {**spec, "status": "disabled", "metrics": None}
        if enabled:
            try:
                frame, provenance = load_index_history(
                    key, result["metadata"]["actual_start"], result["metadata"]["actual_end"],
                    cache_dir=cache_dir, refresh=refresh,
                )
                reference["provenance"] = provenance
                reference.update(compare_index(result["strategy"]["equity"], frame))
                # Keep raw floats outside DataFrame JSON's decimal rounding.
                reference["observations"] = _records(reference["observations"])
                reference["input_fingerprint"] = _fingerprint(reference["observations"])
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
                reference.update(status="unavailable", error=str(exc))
        references[key] = reference
    result["market_benchmarks"] = references
    return result


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--fetch" or sys.argv[2] not in BENCHMARKS:
        raise SystemExit("Usage: python -m core.market_benchmarks --fetch {csi300,csi500}")
    print(json.dumps(_fetch_snapshot(sys.argv[2]), ensure_ascii=True, allow_nan=False))
