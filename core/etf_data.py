"""Isolated, checksummed ETF research snapshots; never touch the stock cache."""

from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd

from core.research_data import normalize_prices, price_fingerprint
from core.stock_history import normalize_history


DEFAULT_ETF_CACHE = Path(__file__).resolve().parents[1] / "data" / "sector_etfs"
# A fixed research universe, NOT the outcome of a historical correlation search.
ETF_UNIVERSE = {
    "512480": {
        "name": "国联安半导体ETF", "sector": "半导体", "symbol": "sh512480",
        "index": "中证全指半导体产品与设备指数",
    },
    "512010": {
        "name": "易方达医药ETF", "sector": "医药", "symbol": "sh512010",
        "index": "沪深300医药卫生指数",
    },
    "159928": {
        "name": "汇添富消费ETF", "sector": "主要消费", "symbol": "sz159928",
        "index": "中证主要消费指数",
    },
    "512800": {
        "name": "华宝银行ETF", "sector": "银行", "symbol": "sh512800",
        "index": "中证银行指数",
    },
    "515220": {
        "name": "国泰煤炭ETF", "sector": "煤炭", "symbol": "sh515220",
        "index": "中证煤炭指数",
    },
    "159611": {
        "name": "广发电力ETF", "sector": "电力公用事业", "symbol": "sz159611",
        "index": "中证全指电力公用事业指数",
    },
}
SOURCES = (
    "Eastmoney/akshare.fund_etf_hist_em", "Tencent/newfqkline/qfqday",
    "Tencent/newfqkline/day+Sina/identity_qfq",
)


@dataclass
class EtfData:
    prices: dict
    coverage: pd.DataFrame
    fingerprint: str
    provenance: dict
    universe: dict


def _checksum(records):
    return hashlib.sha256(json.dumps(
        records, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _records(frame):
    return frame.to_dict("records")


def _validate_identity_factors(payload):
    # Only the unambiguous identity case is supported; no inferred split or
    # dividend transformation from undocumented provider fields.
    if not isinstance(payload, dict) or payload.get("total") != 1:
        raise ValueError("Sina does not confirm an identity-only adjustment history.")
    rows = payload.get("data")
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("Missing identity adjustment evidence.")
    row = rows[0]
    if (
        row.get("d") != "1900-01-01" or float(row.get("f", "nan")) != 1
        or float(row.get("s", "nan")) != 1 or float(row.get("u", "nan")) != 0
    ):
        raise ValueError("Non-identity or unknown Sina adjustment factors.")


def _identity_adjustment_evidence(symbol):
    import requests

    response = requests.get(
        f"https://finance.sina.com.cn/realstock/company/{symbol}/qfq.js", timeout=8,
    )
    response.raise_for_status()
    prefix = f"var {symbol}qfq="
    text = response.text.strip()
    if not text.startswith(prefix):
        raise ValueError("Unexpected Sina factor identity.")
    payload, _ = json.JSONDecoder().raw_decode(text[len(prefix):])
    _validate_identity_factors(payload)
    return {"source": "Sina/qfq.js", "symbol": symbol, "factors": payload,
            "retrieved_at": datetime.now(timezone.utc).isoformat()}


def _fetch_tencent(symbol, start, end):
    import requests

    parts, modes, evidence = [], set(), None
    # The endpoint caps each response at 640 bars. Re-fetch the entire saved
    # span by year instead of appending new bars to an older adjustment snapshot.
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        first, last = max(start, f"{year}-01-01"), min(end, f"{year}-12-31")
        response = requests.get(
            "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get",
            params={"param": f"{symbol},day,{first},{last},640,qfq"}, timeout=8,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("code") != 0:
            raise ValueError("Tencent returned an unsuccessful response.")
        data = payload["data"][symbol]
        mode = "qfqday" if "qfqday" in data else "day"
        bars = data.get(mode, [])
        if not bars:
            continue
        frame = pd.DataFrame(
            [row[:6] for row in bars],
            columns=["date", "open", "close", "high", "low", "volume"],
        )
        frame = frame[frame.date.between(first, last)]
        if not frame.empty:
            if mode == "day" and evidence is None:
                evidence = _identity_adjustment_evidence(symbol)
            modes.add(mode)
            parts.append(frame)
    if not parts:
        raise ValueError("No adjusted ETF history returned.")
    frame = normalize_history(pd.concat(parts, ignore_index=True), start, end)
    frame["volume"] *= 100
    if len(modes) > 1:
        raise ValueError("Tencent adjustment representation changed within the snapshot.")
    return frame, evidence


def _fetch_snapshot(code, start, end):
    import akshare as ak

    errors, evidence = [], None
    with redirect_stdout(sys.stderr):
        try:
            frame = normalize_history(ak.fund_etf_hist_em(
                symbol=code, period="daily", start_date=start.replace("-", ""),
                end_date=end.replace("-", ""), adjust="qfq",
            ), start, end)
            frame["volume"] *= 100
            source = SOURCES[0]
        except Exception as exc:
            errors.append(f"Eastmoney unavailable: {exc}")
            frame, evidence = _fetch_tencent(ETF_UNIVERSE[code]["symbol"], start, end)
            source = SOURCES[2] if evidence else SOURCES[1]
    observations = _records(frame)
    return {
        "schema_version": 1, "asset_type": "ETF", "code": code,
        "symbol": ETF_UNIVERSE[code]["symbol"], "adjust": "qfq",
        "source": source, "volume_unit": "fund_units",
        "requested_start": start, "requested_end": end,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "provider_warnings": errors, "akshare_version": ak.__version__,
        "adjustment_evidence": evidence,
        "fingerprint": _checksum(observations), "observations": observations,
    }


def _fetch_online(code, start, end, timeout=90):
    completed = subprocess.run(
        [sys.executable, "-m", "core.etf_data", "--fetch", code, start, end],
        cwd=str(Path(__file__).resolve().parents[1]), timeout=timeout,
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    return json.loads(completed.stdout)


def _validate_snapshot(snapshot, code):
    if not isinstance(snapshot, dict):
        raise ValueError("ETF snapshot must be an object.")
    if (
        snapshot.get("schema_version") != 1 or snapshot.get("asset_type") != "ETF"
        or snapshot.get("code") != code or snapshot.get("adjust") != "qfq"
        or snapshot.get("symbol") != ETF_UNIVERSE[code]["symbol"]
        or snapshot.get("source") not in SOURCES
        or snapshot.get("volume_unit") != "fund_units"
    ):
        raise ValueError("ETF snapshot identity, adjustment, or source mismatch.")
    fetched = datetime.fromisoformat(snapshot["retrieved_at"])
    if fetched.tzinfo is None:
        raise ValueError("ETF retrieval time needs a timezone.")
    if snapshot["source"] == SOURCES[2]:
        evidence = snapshot.get("adjustment_evidence")
        if (
            not isinstance(evidence, dict) or evidence.get("source") != "Sina/qfq.js"
            or evidence.get("symbol") != snapshot["symbol"]
        ):
            raise ValueError("Missing ETF identity-adjustment evidence.")
        _validate_identity_factors(evidence.get("factors"))
    start, end = snapshot["requested_start"], snapshot["requested_end"]
    if start != pd.Timestamp(start).strftime("%Y-%m-%d") or end != pd.Timestamp(end).strftime("%Y-%m-%d") or start > end:
        raise ValueError("Invalid ETF snapshot request range.")
    raw = snapshot["observations"]
    frame = normalize_history(pd.DataFrame(raw), start, end)
    if len(frame) != len(raw) or snapshot.get("fingerprint") != _checksum(_records(frame)):
        raise ValueError("ETF snapshot checksum or date range mismatch.")
    return frame, fetched


def _save(path, snapshot):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(snapshot, handle, allow_nan=False, ensure_ascii=True)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_etf_history(code, start, end, *, cache_dir=DEFAULT_ETF_CACHE, refresh=False, offline=False):
    if code not in ETF_UNIVERSE:
        raise ValueError(f"Unknown research ETF: {code}")
    start, end = str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())
    if start > end:
        raise ValueError("Start date is after end date.")
    path = Path(cache_dir) / f"{code}_qfq.json"
    cached = None
    notices = []
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        cached_frame, fetched = _validate_snapshot(cached, code)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        cached = None
        notices.append(f"No valid saved ETF snapshot: {exc}")
    status = "offline_snapshot"
    if offline:
        if cached is None:
            raise ValueError(f"{code}: no valid offline ETF snapshot.")
        snapshot, frame = cached, cached_frame
    else:
        age = (datetime.now(timezone.utc) - fetched).total_seconds() if cached else float("inf")
        covers = (
            cached and cached["requested_start"] <= start and cached["requested_end"] >= end
            and cached_frame.date.max() >= end
        )
        if cached and covers and not refresh and 0 <= age < 86400:
            snapshot, frame, status = cached, cached_frame, "fresh_cache"
        else:
            fetch_start = min(start, cached["requested_start"]) if cached else start
            fetch_end = max(end, cached["requested_end"]) if cached else end
            try:
                snapshot = _fetch_online(code, fetch_start, fetch_end)
                frame, _ = _validate_snapshot(snapshot, code)
                if cached and not set(cached_frame.date) <= set(frame.date):
                    raise ValueError("Refreshed ETF history omits saved dates; old snapshot retained.")
            except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError) as exc:
                detail = (exc.stderr or str(exc))[-1000:] if isinstance(exc, subprocess.CalledProcessError) else str(exc)
                if cached is None:
                    raise RuntimeError(f"{code}: ETF download failed: {detail}") from exc
                snapshot, frame, status = cached, cached_frame, "fallback_cache"
                notices.append(f"Refresh failed; using saved snapshot: {detail}")
            else:
                status = "network"
                try:
                    _save(path, snapshot)
                except OSError as exc:
                    notices.append(f"ETF cache not saved: {exc}")
    result = frame[frame.date.between(start, end)].copy().reset_index(drop=True)
    if result.empty:
        raise ValueError(f"{code}: no ETF bars in the requested range.")
    if result.date.max() < end:
        notices.append(f"Requested end {end}; last observed ETF bar {result.date.max()}.")
    if snapshot["requested_start"] > start:
        notices.append(f"Saved request starts {snapshot['requested_start']}; warmup coverage may be insufficient.")
    provenance = {
        **{key: value for key, value in snapshot.items() if key != "observations"},
        "cache_status": status, "warnings": [*snapshot.get("provider_warnings", []), *notices],
    }
    return result, provenance


def load_etf_pool(codes=None, *, start="2022-01-01", end=None, cache_dir=DEFAULT_ETF_CACHE,
                  refresh=False, offline=False, progress=None):
    selected = sorted(ETF_UNIVERSE if codes is None else set(codes))
    if not selected or set(selected) - set(ETF_UNIVERSE):
        raise ValueError("Select known sector ETFs.")
    end = end or datetime.now().strftime("%Y-%m-%d")
    frames, provenance, rows = {}, {}, []
    for number, code in enumerate(selected, 1):
        if progress:
            progress(number, len(selected), code)
        frames[code], provenance[code] = load_etf_history(
            code, start, end, cache_dir=cache_dir, refresh=refresh, offline=offline,
        )
        rows.append({
            "code": code, **ETF_UNIVERSE[code], "asset_type": "ETF", "adjust": "qfq",
            "rows": len(frames[code]), "first_date": frames[code].date.min(),
            "last_date": frames[code].date.max(), "source": provenance[code]["source"],
            "cache_status": provenance[code]["cache_status"],
        })
    prices = normalize_prices(frames)
    return EtfData(prices, pd.DataFrame(rows), price_fingerprint(prices), provenance,
                   {code: dict(ETF_UNIVERSE[code]) for code in selected})


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--fetch" or sys.argv[2] not in ETF_UNIVERSE:
        raise SystemExit("Usage: python -m core.etf_data --fetch CODE START END")
    print(json.dumps(_fetch_snapshot(*sys.argv[2:]), ensure_ascii=True, allow_nan=False))
