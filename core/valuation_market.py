"""Batch inputs for stock valuation, with provider dates and explicit units."""

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from io import BytesIO, StringIO
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from xlrd.biffh import XLRDError
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from core.stock_quotes import CHINA_TZ, sina_symbol


MARKETS = {"A": "A 股", "HK": "港股", "US": "美股"}
SCOPES = {"sh": "上指（沪市主板）", "sz": "深指（深市主板及创业板）", "star": "科创板", "all": "全市场"}
# Legacy index identifiers remain readable in archived reports.
INDEXES = {
    "000300": ("沪深300", 300),
    "000905": ("中证500", 500),
    "000852": ("中证1000", 1000),
    "000510": ("中证A500", 500),
    "000016": ("上证50", 50),
}
MARKET_TZ = {"A": CHINA_TZ, "HK": CHINA_TZ, "US": ZoneInfo("America/New_York")}
FUNDAMENTAL_SOURCE = {
    "A": "东方财富 · 年报业绩报表",
    "HK": "东方财富 · 港股利润表",
    "US": "东方财富 · 美股年度财务指标",
}
QUOTE_SOURCE = "腾讯财经 · 批量行情"
FX_SOURCE = "新浪财经 · 外汇报价"
_CSI = "https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/autofile/cons"
_SINA = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center."
_HKEX = "https://www.hkex.com.hk/eng/services/trading/securities/securitieslists/ListOfSecurities.xlsx"
_NASDAQ = "https://www.nasdaqtrader.com/dynamic/SymDir/"
_EM = "https://datacenter.eastmoney.com/securities/api/data/v1/get"
_EM_A = "https://datacenter-web.eastmoney.com/api/data/v1/get"
_FX_URL = "https://hq.sinajs.cn/list=fx_shkdcny,fx_susdcny"
_US_OTHER = re.compile(r"\b(?:preferred|preference|warrants?|units|rights|depositary|depository|ADR|ADS|REIT)\b", re.I)
_A_FINANCE = ("银行", "保险", "证券", "多元金融", "信托", "期货", "其他金融")
_US_CODE = re.compile(r"[A-Z][A-Z0-9]{0,9}(?:\.[A-Z0-9]{1,4})?")
REPORT_MAX_AGE = 550
QUOTE_MAX_AGE = 7
QUOTE_REFRESH_SECONDS = 30


@dataclass(frozen=True)
class Listing:
    code: str
    name: str
    symbol: str
    report_code: str


@dataclass(frozen=True)
class Universe:
    members: tuple[Listing, ...]
    source: str
    as_of: date | None = None


@dataclass(frozen=True)
class Quote:
    price: float
    time: datetime
    currency: str


@dataclass(frozen=True)
class Report:
    eps: float | None
    currency: str
    end: date
    announced: date | None
    basis: str
    industry: str
    financial: bool


@dataclass(frozen=True)
class Fx:
    cny_per_unit: float
    time: datetime


def _get(url, *, timeout=(5, 10), **kwargs):
    response = requests.get(url, timeout=timeout, **kwargs)
    response.raise_for_status()
    return response


def _parallel(fn, items):
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(fn, items))


def _chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def _date(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _number(value):
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _a_listing(code, name):
    code = str(code).zfill(6)
    if not re.fullmatch(r"\d{6}", code):
        raise ValueError("无效 A 股代码")
    return Listing(code, str(name), sina_symbol(code), code)


def parse_index(frame, index, today):
    dates = pd.to_datetime(frame["日期Date"], format="%Y%m%d", errors="raise").dt.date
    if (
        len(frame) != INDEXES[index][1] or dates.nunique() != 1
        or not today - timedelta(days=10) <= dates.iloc[0] <= today
        or not frame["指数代码 Index Code"].astype(str).str.zfill(6).eq(index).all()
    ):
        raise ValueError("指数成分的代码、日期或数量与预期不符")
    members = tuple(_a_listing(code, name) for code, name in
                    zip(frame["成份券代码Constituent Code"], frame["成份券名称Constituent Name"]))
    if len({member.code for member in members}) != len(members):
        raise ValueError("指数成分有重复代码")
    return Universe(members, "中证指数有限公司", dates.iloc[0])


_INDEX_CACHE = Path(__file__).resolve().parents[1] / "data" / "index_cache"


def _save_index(frame, cache):
    # Concurrent scans must never see a partially written list.
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache.parent, delete=False) as tmp:
            frame.to_csv(tmp, index=False)
        Path(tmp.name).replace(cache)
    except OSError:
        # A read-only cache must not prevent using a validated download.
        pass


def fetch_index(index, today):
    if index not in INDEXES:
        raise ValueError("未知指数")
    cache = _INDEX_CACHE / f"{index}.csv"
    url = f"{_CSI}/{index}cons.xls"
    for seconds in (10, 30):
        try:
            params = {"date": today.isoformat()} if seconds == 30 else None
            raw = _get(url, timeout=(5, seconds), params=params).content
            frame = pd.read_excel(BytesIO(raw), dtype=str, engine="xlrd")
            pool = parse_index(frame, index, today)
        except (requests.RequestException, ValueError, KeyError, XLRDError, OSError) as error:
            try:
                cached = parse_index(pd.read_csv(cache, dtype=str, encoding="utf-8"), index, today)
            except (OSError, ValueError, KeyError):
                if seconds == 30:
                    raise error from None
                continue
            return Universe(cached.members, "中证指数有限公司（本地缓存）", cached.as_of)
        _save_index(frame, cache)
        return pool


def _a_catalog():
    total = int(_get(_SINA + "getHQNodeStockCount", params={"node": "hs_a"}).json())
    if not 0 < total < 20_000:
        raise ValueError("A 股目录数量异常")

    def page(number):
        return _get(_SINA + "getHQNodeData", params={
            "page": number, "num": 100, "sort": "symbol", "asc": 1, "node": "hs_a",
        }).json()

    members = {}
    for part in _parallel(page, range(1, (total + 99) // 100 + 1)):
        if not isinstance(part, list):
            raise ValueError("A 股目录分页返回异常")
        for row in part:
            member = _a_listing(row["code"], row["name"])
            if row["symbol"] != member.symbol or member.code in members:
                raise ValueError("A 股目录代码不一致或重复")
            members[member.code] = member
    if len(members) != total:
        raise ValueError(f"A 股目录不完整：{len(members)}/{total}")
    return Universe(tuple(members.values()), "新浪财经 · 沪深京 A 股目录")


def fetch_board(scope):
    prefixes = {"sh": ("600", "601", "603", "605"), "sz": ("00", "30"), "star": ("688", "689")}
    if scope not in prefixes:
        raise ValueError("未知板块")
    catalog = fetch_catalog("A")
    members = tuple(m for m in catalog.members if m.code.startswith(prefixes[scope]))
    if not members:
        raise ValueError(f"{SCOPES[scope]}无可用股票")
    return Universe(members, f"{catalog.source} · {SCOPES[scope]}", catalog.as_of)


def _hk_catalog():
    frame = pd.read_excel(BytesIO(_get(_HKEX).content), header=2, dtype=str, keep_default_na=False, engine="openpyxl")
    frame = frame[frame["Category"].eq("Equity") & frame["Sub-Category"].isin(
        ["Equity Securities (Main Board)", "Equity Securities (GEM)"]
    )]
    rows = [(code.zfill(5), name, isin) for code, name, isin in
            zip(frame["Stock Code"], frame["Name of Securities"], frame["ISIN"])]
    regular = {}
    for code, _, isin in rows:
        if isin and not code.startswith("8"):
            regular.setdefault(isin, set()).add(code)
    # Only link a dual counter to its reporting ticker with an unambiguous common ISIN.
    members = []
    for code, name, isin in rows:
        if not re.fullmatch(r"\d{5}", code):
            raise ValueError("港交所股票代码格式异常")
        others = regular.get(isin, set())
        report_code = next(iter(others)) if code.startswith("8") and len(others) == 1 else code
        members.append(Listing(code, name, "hk" + code, report_code))
    return Universe(tuple(members), "港交所 · 主板与创业板股票名单")


def _us_catalog():
    parts = _parallel(lambda path: _get(_NASDAQ + path).text, ("nasdaqlisted.txt", "otherlisted.txt"))
    members = {}
    for text, code_field in zip(parts, ("Symbol", "CQS Symbol")):
        rows = csv.DictReader(StringIO(text), delimiter="|")
        if not {code_field, "Test Issue", "ETF", "Security Name"} <= set(rows.fieldnames or ()):
            raise ValueError("美国交易所目录字段不全")
        for row in rows:
            code = str(row.get(code_field) or "").replace("/", ".")
            name = row.get("Security Name") or ""
            if row.get("Test Issue") != "N" or row.get("ETF") != "N" or _US_OTHER.search(name):
                continue
            if _US_CODE.fullmatch(code):
                members[code] = Listing(code, name, "us" + code, code)
    return Universe(tuple(members.values()), "Nasdaq Trader · Nasdaq 及其他交易所证券名录")


def fetch_catalog(market):
    result = {"A": _a_catalog, "HK": _hk_catalog, "US": _us_catalog}[market]()
    if not result.members or len({member.code for member in result.members}) != len(result.members):
        raise ValueError("股票目录为空或有重复代码")
    return result


def parse_quotes(text, market, listings, now):
    requested = {member.symbol: member.code for member in listings}
    format_ = {"A": "%Y%m%d%H%M%S", "HK": "%Y/%m/%d %H:%M:%S", "US": "%Y-%m-%d %H:%M:%S"}[market]
    quotes = {}
    for line in text.splitlines():
        match = re.fullmatch(r'v_([A-Za-z0-9._-]+)="([^"]*)";', line.strip())
        if match is None or match[1] not in requested:
            continue
        fields = match[2].split("~")
        if len(fields) < 31:
            continue
        code = requested[match[1]]
        identity = fields[2]
        if identity != code and not (market == "US" and identity.rsplit(".", 1)[0] == code):
            continue
        price, volume = _number(fields[3]), _number(fields[6])
        if not price or price <= 0 or not volume or volume <= 0:
            continue
        try:
            quote_time = datetime.strptime(fields[30], format_).replace(tzinfo=MARKET_TZ[market])
        except ValueError:
            continue
        if quote_time > now + timedelta(minutes=5) or quote_time < now - timedelta(days=QUOTE_MAX_AGE):
            continue
        currency = fields[75] if market == "HK" and len(fields) > 75 else {"A": "CNY", "US": "USD"}.get(market)
        if currency:
            quotes[code] = Quote(price, quote_time, currency)
    return quotes


def quote_session(quotes):
    return max((quote.time.date() for quote in quotes.values()), default=None)


def fetch_quotes(market, listings):
    def batch(members):
        try:
            raw = _get("https://qt.gtimg.cn/q=" + ",".join(member.symbol for member in members)).content
            return parse_quotes(raw.decode("gb18030"), market, members, datetime.now(timezone.utc)), 0
        except (requests.RequestException, UnicodeError):
            return {}, 1

    quotes, failed = {}, 0
    for observations, errors in _parallel(batch, _chunks(listings, 250)):
        quotes.update(observations)
        failed += errors
    return quotes, failed


def fetch_fx():
    now = datetime.now(CHINA_TZ)
    rates = {}
    text = _get(_FX_URL, headers={"Referer": "https://finance.sina.com.cn/"}).content.decode("gb18030")
    for line in text.splitlines():
        match = re.fullmatch(r'var hq_str_fx_s(hkd|usd)cny="([^"]*)";', line.strip())
        if match is None:
            continue
        items = next(csv.reader([match[2]]))
        rate = _number(items[8]) if len(items) >= 18 else None
        if not rate or rate <= 0:
            continue
        stamp = datetime.fromisoformat(items[17] + "T" + items[0]).replace(tzinfo=CHINA_TZ)
        if now - timedelta(days=QUOTE_MAX_AGE) <= stamp <= now + timedelta(minutes=5):
            rates[match[1].upper()] = Fx(rate, stamp)
    return rates


def _em_pages(url, params):
    def request(page):
        payload = _get(url, params={**params, "pageSize": 500, "pageNumber": page, "client": "PC" if url == _EM else "WEB"}).json()
        if payload.get("code") == 9201:
            return 0, 0, []
        result = payload.get("result")
        if not payload.get("success") or not isinstance(result, dict) or not isinstance(result.get("data"), list):
            raise ValueError(f"财报接口异常：{payload.get('message', '响应格式错误')}")
        return int(result["pages"]), int(result["count"]), result["data"]

    pages, count, first = request(1)
    if not 0 <= pages <= 150:
        raise ValueError("财报分页总数异常")
    rows = list(first)
    for _, _, extra in _parallel(request, range(2, pages + 1)):
        rows.extend(extra)
    if len(rows) != count:
        raise ValueError(f"财报分页不完整：{len(rows)}/{count}")
    return rows


def _a_report_rows(today, codes):
    cutoff = today - timedelta(days=REPORT_MAX_AGE)
    periods = [date(year, 12, 31) for year in range(cutoff.year, today.year)]
    groups = _chunks(sorted(set(codes)), 150) if codes is not None else [None]

    def pull(job):
        period, group = job
        filter_ = f"(REPORTDATE='{period}')(SECURITY_TYPE_CODE=\"058001001\")"
        if group is not None:
            if not all(re.fullmatch(r"\d{6}", code) for code in group):
                raise ValueError("A 股代码格式异常")
            filter_ += "(SECURITY_CODE in (" + ",".join(f'"{code}"' for code in group) + "))"
        return _em_pages(_EM_A, {
            "reportName": "RPT_LICO_FN_CPD", "source": "WEB",
            "columns": "SECURITY_CODE,REPORTDATE,NOTICE_DATE,BASIC_EPS,DEDUCT_BASIC_EPS,BOARD_NAME",
            "sortColumns": "SECURITY_CODE,NOTICE_DATE", "sortTypes": "1,-1", "filter": filter_,
        })

    jobs = [(period, group) for period in periods for group in groups]
    return [row for part in _parallel(pull, jobs) for row in part]


def _overseas_report_rows(market, today):
    cutoff = today - timedelta(days=REPORT_MAX_AGE)
    params = {"filter": f"(DATE_TYPE_CODE=\"001\")(REPORT_DATE>='{cutoff}')",
              "sortColumns": "REPORT_DATE,SECUCODE", "sortTypes": "-1,1"}
    if market == "HK":
        items = ",".join(f'"00{org}02700{kind}"' for org in range(1, 5) for kind in (2, 3))
        params["filter"] += f"(STD_ITEM_CODE in ({items}))"
        params.update(
            reportName="RPT_HKF10_FN_INCOME", source="F10",
            columns="SECUCODE,SECURITY_CODE,REPORT_DATE,CURRENCY_CODE,STD_ITEM_CODE,AMOUNT,ORG_TYPE",
            sortColumns="REPORT_DATE,SECUCODE,STD_ITEM_CODE", sortTypes="-1,1,1",
        )
    else:
        params.update(
            reportName="RPT_USF10_FN_GMAININDICATOR", source="SECURITIES",
            columns="SECUCODE,SECURITY_CODE,NOTICE_DATE,REPORT_DATE,CURRENCY_ABBR,DILUTED_EPS,BASIC_EPS,ORGTYPE",
        )
    return _em_pages(_EM, params)


def parse_reports(market, rows, today):
    reports = {}
    for row in rows:
        code = str(row.get("SECURITY_CODE") or "")
        end = _date(row.get("REPORTDATE" if market == "A" else "REPORT_DATE"))
        announced = _date(row.get("NOTICE_DATE"))
        if (
            not code or end is None or not today - timedelta(days=REPORT_MAX_AGE) <= end <= today
            or (market != "HK" and (announced is None or not end <= announced <= today))
        ):
            continue
        if market == "A":
            eps, basis = _number(row.get("DEDUCT_BASIC_EPS")), "年报扣非基本 EPS"
            if eps is None:
                eps, basis = _number(row.get("BASIC_EPS")), "年报基本 EPS"
            currency, industry = "CNY", row.get("BOARD_NAME") or ""
            financial = any(word in industry for word in _A_FINANCE)
        elif market == "HK":
            item = str(row.get("STD_ITEM_CODE") or "")
            if not re.fullmatch(r"00[1-4]02700[23]", item):
                continue
            eps, basis = _number(row.get("AMOUNT")), "年报摊薄 EPS" if item.endswith("3") else "年报基本 EPS"
            currency, industry = row.get("CURRENCY_CODE") or "", row.get("ORG_TYPE") or ""
            financial = industry != "004"
        else:
            code = code.replace("_", ".")
            if str(row.get("SECUCODE")).rsplit(".", 1)[0].replace("_", ".") != code:
                continue
            eps, basis = _number(row.get("DILUTED_EPS")), "年报摊薄 EPS"
            if eps is None:
                eps, basis = _number(row.get("BASIC_EPS")), "年报基本 EPS"
            currency, industry = row.get("CURRENCY_ABBR") or "", row.get("ORGTYPE") or ""
            financial = industry != "一般企业"
        ranking = (end, announced or end, eps is not None, basis != "年报基本 EPS")
        found = reports.get(code)
        if found is None or ranking > found[0]:
            reports[code] = ranking, Report(eps, currency, end, announced, basis, industry, financial)
    return {code: item[1] for code, item in reports.items()}


def fetch_reports(market, today, codes=None):
    rows = _a_report_rows(today, codes) if market == "A" else _overseas_report_rows(market, today)
    return parse_reports(market, rows, today)
