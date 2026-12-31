"""股票数据获取层：akshare + SQLite 缓存 + 拼音索引"""
import os
import json
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta

import pandas as pd
import akshare as ak
from pypinyin import lazy_pinyin, Style

from core.stock_history import fetch_history, normalize_history
from core.stock_quotes import CHINA_TZ, fetch_a_quote, sina_symbol

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "data", "stocks.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

REALTIME_TTL = 60
KLINE_TTL = 300


def _get_conn():
    return sqlite3.connect(DB_PATH)


def _init_db():
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS spot_cache (
            market TEXT, code TEXT, name TEXT,
            pinyin TEXT, initials TEXT,
            latest_price REAL, change_pct REAL,
            fetched_at REAL,
            PRIMARY KEY (market, code)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS kline (
            market TEXT, code TEXT, date TEXT,
            open REAL, high REAL, low REAL, close REAL, volume REAL,
            adjust TEXT,
            PRIMARY KEY (market, code, date, adjust)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS realtime_quote_cache (
            market TEXT, code TEXT,
            latest_price REAL, change_pct REAL,
            fetched_at REAL,
            PRIMARY KEY (market, code)
        )
        """
    )
    # Legacy "realtime" records have no provider time and must not become live quotes.
    cur.execute(
        """CREATE TABLE IF NOT EXISTS quote_snapshots (
            market TEXT, code TEXT, payload TEXT NOT NULL, fetched_at REAL NOT NULL,
            PRIMARY KEY (market, code)
        )"""
    )
    cur.execute(
        """CREATE TABLE IF NOT EXISTS kline_refresh (
            market TEXT, code TEXT, adjust TEXT,
            requested_start TEXT, requested_end TEXT, fetched_at REAL,
            source TEXT, volume_unit TEXT,
            PRIMARY KEY (market, code, adjust)
        )"""
    )
    conn.commit()
    conn.close()


_init_db()

_MARKET_FUNCS = {
    "A": {"spot": ak.stock_zh_a_spot_em, "hist": ak.stock_zh_a_hist},
    "HK": {"spot": ak.stock_hk_spot_em, "hist": ak.stock_hk_hist},
    "US": {"spot": ak.stock_us_spot_em, "hist": ak.stock_us_hist},
}


def _normalize_code(market: str, code: str) -> str:
    """统一 A 股代码格式：去掉 sh/sz/bj 前缀，避免不同数据源导致同一只股票出现多条记录"""
    code = str(code).strip()
    if market == "A":
        for prefix in ("sh", "sz", "bj"):
            if code.lower().startswith(prefix):
                return code[len(prefix):]
    return code


def _normalize_spot_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "代码": "code", "名称": "name",
        "最新价": "latest_price", "涨跌幅": "change_pct",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    keep = [c for c in ["code", "name", "latest_price", "change_pct"] if c in df.columns]
    return df[keep].copy()


def _normalize_hist_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "日期": "date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    keep = [c for c in ["date", "open", "high", "low", "close", "volume"] if c in df.columns]
    return df[keep].copy()


def _add_pinyin(name: str):
    if not name:
        return "", ""
    try:
        full = "".join(lazy_pinyin(str(name)))
        initials = "".join(lazy_pinyin(str(name), style=Style.FIRST_LETTER))
    except Exception:
        return str(name), str(name)
    return full, initials


def _fetch_spot_with_retry(func, max_attempts=5, base_delay=2.0):
    """带退避重试的 spot 拉取。akshare East Money 接口偶发断连"""
    last_err = None
    for i in range(max_attempts):
        try:
            return func()
        except Exception as e:
            last_err = e
            if i < max_attempts - 1:
                time.sleep(base_delay * (2 ** i))
    raise RuntimeError(f"{max_attempts} 次重试均失败: {last_err}")


# 备选 spot 函数：东财失败时用新浪（更慢但更稳）
_FALLBACK_SPOT_FUNCS = {
    "A": "stock_zh_a_spot",
}


def _to_sina_prefix(code: str) -> str:
    """A 股代码转新浪格式（带 sh/sz/bj 前缀）"""
    code = str(code).strip()
    if code.lower().startswith(("sh", "sz", "bj")):
        return code.lower()
    if not code.isdigit() or len(code) != 6:
        return code
    return sina_symbol(code)


def fetch_spot(market: str) -> pd.DataFrame:
    """拉取全市场实时行情并写缓存"""
    func = _MARKET_FUNCS[market]["spot"]
    try:
        df = _fetch_spot_with_retry(func)
    except Exception as primary_err:
        fallback_name = _FALLBACK_SPOT_FUNCS.get(market)
        if fallback_name and hasattr(ak, fallback_name):
            try:
                df = _fetch_spot_with_retry(getattr(ak, fallback_name), max_attempts=3)
            except Exception as fallback_err:
                raise RuntimeError(
                    f"主数据源失败: {primary_err}; 备选数据源也失败: {fallback_err}"
                )
        else:
            raise primary_err

    df = _normalize_spot_columns(df)
    if "name" in df.columns:
        df["pinyin"] = df["name"].apply(lambda s: _add_pinyin(s)[0])
        df["initials"] = df["name"].apply(lambda s: _add_pinyin(s)[1])
    else:
        df["pinyin"] = ""
        df["initials"] = ""

    conn = _get_conn()
    # 先清空该市场的旧缓存，避免不同数据源（东财 vs 新浪）的代码格式混在一起
    conn.execute("DELETE FROM spot_cache WHERE market=?", (market,))
    now = time.time()
    rows = []
    for _, r in df.iterrows():
        rows.append((
            market, _normalize_code(market, str(r.get("code", ""))),
            str(r.get("name", "")),
            str(r.get("pinyin", "")), str(r.get("initials", "")),
            float(r["latest_price"]) if pd.notna(r.get("latest_price")) else None,
            float(r["change_pct"]) if pd.notna(r.get("change_pct")) else None,
            now,
        ))
    conn.executemany(
        "INSERT OR REPLACE INTO spot_cache VALUES (?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()
    return df


def search_stocks(query: str, market: str = "A", limit: int = 30) -> pd.DataFrame:
    """搜索股票：匹配 代码/名称/拼音/首字母

    股票目录与价格分开：目录已有数据就本地搜索，价格由调用方逐只刷新。
    目录可手工更新；精确 A 股代码不依赖全市场列表。
    """
    q = _normalize_code(market, (query or "").strip().lower())
    if not q:
        return pd.DataFrame()

    if market == "A" and q.isdigit() and len(q) == 6:
        quote = get_realtime_quote_fresh(q, market)
        if quote.get("name"):
            return pd.DataFrame([quote])
        return pd.DataFrame()

    last_refresh = get_spot_last_refresh(market)
    if not last_refresh:
        try:
            fetch_spot(market)
        except Exception:
            pass  # 拉取失败时用旧缓存兜底

    conn = _get_conn()
    pat = f"%{q}%"
    df = pd.read_sql(
        """
        SELECT code, name, pinyin, initials, latest_price, change_pct
        FROM spot_cache WHERE market=?
        AND (LOWER(code) LIKE ? OR name LIKE ? OR pinyin LIKE ? OR initials LIKE ?)
        LIMIT ?
        """,
        conn,
        params=(market, pat, pat, pat, pat, limit),
    )
    conn.close()
    return df


def get_spot_last_refresh(market: str):
    """返回 market 的 spot 缓存最后刷新时间（Unix 秒），无则返回 None"""
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute("SELECT MAX(fetched_at) FROM spot_cache WHERE market=?", (market,))
    row = cur.fetchone()
    conn.close()
    return row[0] if row and row[0] else None



def _normalize_us_symbol(symbol: str) -> list:
    """美股代码兼容格式：返回所有候选前缀，依次重试"""
    s = symbol.strip().upper()
    if "." in s:
        return [s]
    return [f"105.{s}", f"106.{s}", s]


def _fetch_hist_with_retry(func, kwargs, max_attempts=5, base_delay=2.0):
    """带指数退避重试的 hist 拉取。akshare HTTP 偶发 RemoteDisconnected"""
    last_err = None
    for i in range(max_attempts):
        try:
            return func(**kwargs)
        except Exception as e:
            last_err = e
            if i < max_attempts - 1:
                time.sleep(base_delay * (2 ** i))
    raise RuntimeError(f"{max_attempts} 次重试均失败: {last_err}")


def get_kline(symbol: str, market: str, start: str = None,
              end: str = None, adjust: str = "hfq", force_refresh: bool = False) -> pd.DataFrame:
    """按请求范围及刷新时间缓存日线；失败回退时保留来源和告警。"""
    symbol = _normalize_code(market, symbol or "")
    if market not in _MARKET_FUNCS or adjust not in ("", "qfq", "hfq"):
        raise ValueError("Unsupported market or adjustment")
    if not start:
        start = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y%m%d")
    if not end:
        end = datetime.now().strftime("%Y%m%d")
    start_iso = pd.Timestamp(start).strftime("%Y-%m-%d")
    end_iso = pd.Timestamp(end).strftime("%Y-%m-%d")
    if start_iso > end_iso:
        raise ValueError("Start date must not exceed end date")
    with closing(_get_conn()) as conn:
        saved = pd.read_sql(
            """SELECT date, open, high, low, close, volume FROM kline
               WHERE market=? AND code=? AND adjust=? ORDER BY date""",
            conn, params=(market, symbol, adjust),
        )
        meta = conn.execute(
            """SELECT requested_start, requested_end, fetched_at, source, volume_unit
               FROM kline_refresh WHERE market=? AND code=? AND adjust=?""",
            (market, symbol, adjust),
        ).fetchone()
    cached = saved[saved.date.between(start_iso, end_iso)].copy().reset_index(drop=True)
    provenance = {
        "source": meta[3] if meta else "legacy/unknown",
        "volume_unit": meta[4] if meta else "unknown",
        "fetched_at": meta[2] if meta else None,
        "adjust": adjust,
    }
    if (
        not force_refresh and meta and not cached.empty
        and meta[0] <= start_iso and meta[1] >= end_iso
        and 0 <= time.time() - meta[2] < KLINE_TTL
    ):
        cached.attrs.update(provenance, cache_status="fresh_cache")
        return cached

    # Refresh the complete saved span so adjustment changes never splice two scales.
    fetch_start = min(start_iso, saved.date.min()) if not saved.empty else start_iso
    fetch_end = max(end_iso, saved.date.max()) if not saved.empty else end_iso
    try:
        fresh, info = fetch_history(symbol, market, fetch_start, fetch_end, adjust)
        fresh = normalize_history(fresh, fetch_start, fetch_end)
        if not set(saved.date).issubset(set(fresh.date)):
            raise ValueError("历史接口返回不完整，未覆盖原缓存全部日期；保留原序列")
    except Exception as exc:
        if cached.empty:
            raise RuntimeError(f"{market} {symbol} 日线获取失败: {exc}") from exc
        cached.attrs.update(provenance, cache_status="fallback_cache", warning=str(exc))
        return cached

    fetched_at = time.time()
    with closing(_get_conn()) as conn, conn:
        conn.executemany(
            "INSERT OR REPLACE INTO kline VALUES (?,?,?,?,?,?,?,?,?)",
            [(market, symbol, row.date, row.open, row.high, row.low, row.close, row.volume, adjust)
             for row in fresh.itertuples()],
        )
        conn.execute(
            "INSERT OR REPLACE INTO kline_refresh VALUES (?,?,?,?,?,?,?,?)",
            (market, symbol, adjust, fetch_start, fetch_end, fetched_at, info["source"], info["volume_unit"]),
        )
    result = fresh[fresh.date.between(start_iso, end_iso)].copy().reset_index(drop=True)
    result.attrs.update(info, fetched_at=fetched_at, adjust=adjust, cache_status="network")
    return result


def get_index_kline(symbol: str = "sh000300", start: str = None,
                    end: str = None) -> pd.DataFrame:
    """获取指数 K 线（默认沪深300），用网易/新浪源（东财 push2his 被封）

    symbol 格式:
        "sh000300" 沪深300, "sh000001" 上证综指,
        "sz399001" 深证成指, "sz399006" 创业板指
    返回: date, open, high, low, close, volume 列的 DataFrame
    """
    if not start:
        start = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y%m%d")
    if not end:
        end = datetime.now().strftime("%Y%m%d")

    try:
        df = _fetch_hist_with_retry(
            ak.stock_zh_index_daily,
            {"symbol": symbol},
            max_attempts=3,
        )
    except Exception as e:
        raise RuntimeError(f"指数 {symbol} 拉取失败: {e}")

    if df is None or df.empty:
        return pd.DataFrame()

    # 网易/新浪源返回的列已经是英文: date, open, high, low, close, volume
    # 日期格式 "YYYY-MM-DD"
    df = df.copy()
    if "date" in df.columns:
        df["date"] = df["date"].astype(str)
        start_iso = f"{start[:4]}-{start[4:6]}-{start[6:8]}"
        end_iso = f"{end[:4]}-{end[4:6]}-{end[6:8]}"
        df = df[(df["date"] >= start_iso) & (df["date"] <= end_iso)]

    return df.reset_index(drop=True)


def get_realtime_quote(symbol: str, market: str) -> dict:
    """兼容入口：所有页面统一走单股报价及短期缓存。"""
    return get_realtime_quote_fresh(symbol, market)


def _legacy_quote(symbol: str, market: str) -> dict:
    """旧目录价格没有行情时间，只能作为显式标注的离线参考。"""
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT code, name, latest_price, change_pct, fetched_at FROM spot_cache WHERE market=? AND code=?",
        (market, symbol),
    )
    row = cur.fetchone()
    conn.close()
    if not row:
        return {}
    return {
        "code": row[0], "name": row[1],
        "latest_price": row[2], "change_pct": row[3],
        "fetched_at": row[4], "quote_time": None,
        "source": "legacy/spot_cache", "quote_kind": "unknown",
    }


def _fetch_daily_quote(symbol, market):
    today = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    frame, info = fetch_history(symbol, market, start, today, "")
    last = frame.iloc[-1]
    previous = frame.close.iloc[-2] if len(frame) >= 2 else None
    return {
        "code": symbol, "latest_price": float(last.close),
        "change_pct": round((last.close / previous - 1) * 100, 2) if previous else None,
        "quote_time": str(last.date), "quote_kind": "daily_close",
        "source": info["source"], "price_adjust": "",
    }


def get_realtime_quote_fresh(symbol: str, market: str, force_refresh: bool = False) -> dict:
    """A 股真实报价；保留源时间，失败不得把旧缓存重新标记为最新。"""
    symbol = _normalize_code(market, symbol)
    if market not in _MARKET_FUNCS:
        raise ValueError(f"Unsupported market: {market}")
    with closing(_get_conn()) as conn:
        row = conn.execute(
            "SELECT payload, fetched_at FROM quote_snapshots WHERE market=? AND code=?",
            (market, symbol),
        ).fetchone()
    saved = json.loads(row[0]) if row else None
    if saved and not force_refresh and 0 <= time.time() - row[1] < REALTIME_TTL:
        return {**saved, "cache_status": "fresh_cache"}
    try:
        fresh = fetch_a_quote(symbol) if market == "A" else _fetch_daily_quote(symbol, market)
        # Never replace a known quote with a provider response that has moved backwards.
        if saved and saved.get("quote_time") and fresh["quote_time"] < saved["quote_time"]:
            raise ValueError("报价接口时间早于已保存报价")
        fresh.update(market=market, fetched_at=time.time())
        if not fresh.get("name"):
            fresh["name"] = _legacy_quote(symbol, market).get("name", "")
        with closing(_get_conn()) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO quote_snapshots VALUES (?,?,?,?)",
                (market, symbol, json.dumps(fresh, ensure_ascii=True, allow_nan=False), fresh["fetched_at"]),
            )
        return {**fresh, "cache_status": "network"}
    except Exception as exc:
        fallback = saved or _legacy_quote(symbol, market)
        return {
            **fallback, "code": symbol, "market": market,
            "cache_status": "fallback_cache" if fallback else "unavailable",
            "warning": str(exc),
        }


def quote_status(quote):
    status = quote.get("cache_status")
    if status == "unavailable":
        return "报价不可用"
    if status == "fallback_cache":
        return "旧缓存 / 刷新失败"
    if quote.get("quote_kind") == "daily_close":
        return "日线收盘 / 非实时"
    quote_day = str(quote.get("quote_time") or "")[:10]
    if quote_day and quote_day < datetime.now(CHINA_TZ).strftime("%Y-%m-%d"):
        return "较早交易日报价"
    return "短期缓存" if status == "fresh_cache" else "接口报价"


def refresh_realtime_quotes(df: pd.DataFrame, market: str, progress=None,
                            force_refresh: bool = False) -> pd.DataFrame:
    """逐只刷新价格及来源；不保留与新报价不配套的旧涨跌幅。"""
    if df is None or df.empty:
        return df
    if "code" not in df.columns:
        return df

    updated = df.copy()
    fields = ["latest_price", "change_pct", "quote_time", "source", "quote_kind", "cache_status", "warning"]
    for field in fields:
        if field not in updated.columns:
            updated[field] = None
    updated["quote_status"] = None
    total = len(updated)
    for i, code in enumerate(updated["code"]):
        quote = get_realtime_quote_fresh(code, market, force_refresh=force_refresh)
        for field in fields:
            updated.iat[i, updated.columns.get_loc(field)] = quote.get(field)
        updated.iat[i, updated.columns.get_loc("quote_status")] = quote_status(quote)
        if quote.get("name") and "name" in updated.columns:
            updated.iat[i, updated.columns.get_loc("name")] = quote["name"]
        if progress is not None:
            progress.progress((i + 1) / total, text=f"获取报价 {i+1}/{total} 只...")
    return updated
