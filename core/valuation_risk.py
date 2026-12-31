"""CAPM inputs shared across a market scan, plus matched weekly stock returns."""

import calendar
from datetime import date, datetime, timedelta
import json
from statistics import covariance, variance
from time import sleep
from zoneinfo import ZoneInfo

from lxml import etree, html
import requests

from core.valuation_estimates import Risk
from core.valuation_market import _date, _EM_A, _em_pages, _get, _number


ERP_SOURCE = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/ctryprem.html"
ERP_ATTEMPTS = 3
ERP_TIMEOUT = (8, 12)
HKMA = "https://api.hkma.gov.hk/public/market-data-and-statistics/monthly-statistical-bulletin/financial/monetary-statistics"
YAHOO_WEEKLY = "https://query1.finance.yahoo.com/v8/finance/chart/"
SINA_WEEKLY = "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData"
BENCHMARKS = {"A": ("沪深300", "sh000300"), "HK": ("恒生指数", "^HSI"), "US": ("标普500", "^GSPC")}
COUNTRIES = {"A": "China", "HK": "Hong Kong", "US": "United States"}


def parse_premiums(content, session):
    try:
        page = html.fromstring(content)
    except etree.ParserError:
        raise ValueError("市场风险溢价报表格式异常") from None
    labels = page.xpath("//*[contains(text(),'Last updated:')]/text()")
    try:
        as_of = next((datetime.strptime(t.strip(), "Last updated: %B %d, %Y").date()
                      for t in labels if t.strip().startswith("Last updated:") and "," in t), None)
    except ValueError:
        raise ValueError("市场风险溢价报表日期格式异常") from None
    if not as_of or not 0 <= (session - as_of).days <= 400:
        raise ValueError("市场风险溢价日期缺失或超期")
    premiums = {}
    for table in page.xpath("//table"):
        column = None
        for row in table.xpath("./tr|./tbody/tr|./thead/tr"):
            fields = [" ".join(cell.text_content().split()) for cell in row.xpath("./td|./th")]
            if not fields:
                continue
            if fields[0] == "Country" and "Equity Risk Premium" in fields:
                column = fields.index("Equity Risk Premium")
            elif (column is not None and len(fields) > column and fields[0] in COUNTRIES.values()
                  and fields[column].endswith("%")):
                value = _number(fields[column][:-1])
                if value and 0 < value < 100:
                    premiums[fields[0]] = (value / 100, as_of)
    return premiums


def _premium_report():
    for attempt in range(1, ERP_ATTEMPTS + 1):
        try:
            return _get(ERP_SOURCE, timeout=ERP_TIMEOUT).content
        except requests.RequestException as exc:
            status = exc.response.status_code if exc.response is not None else None
            if isinstance(exc, requests.exceptions.SSLError):
                reason, transient = "安全连接失败", False
            elif isinstance(exc, requests.Timeout):
                reason, transient = "请求超时", True
            elif isinstance(exc, (requests.ConnectionError, requests.exceptions.ChunkedEncodingError)):
                reason, transient = "连接中断或无法连接", True
            else:
                reason = f"服务返回 HTTP {status}" if status else "请求失败"
                transient = status in (408, 500, 502, 503, 504)
            if not transient or attempt == ERP_ATTEMPTS:
                raise ValueError(f"纽约大学 Damodaran 市场风险溢价{reason}（已尝试 {attempt} 次）") from exc
            sleep(0.5 * 2 ** (attempt - 1))


def premiums(session):
    result = parse_premiums(_premium_report(), session)
    if not result:
        raise ValueError("未取得 Damodaran 市场风险溢价")
    return result


def treasury(currency, session):
    if currency == "HKD":
        rows = _get(HKMA, params={"pagesize": 6}).json()["result"]["records"]
        for row in rows:
            month = date.fromisoformat(row["end_of_month"] + "-01")
            end = month.replace(day=calendar.monthrange(month.year, month.month)[1])
            rate = _number(row.get("yield_govbond_10y"))
            if 0 <= (session - end).days <= 75 and rate is not None:
                return rate / 100, end
    elif currency in ("CNY", "USD"):
        field = {"CNY": "EMM00166466", "USD": "EMG00001310"}[currency]
        rows = _em_pages(_EM_A, {
            "reportName": "RPTA_WEB_TREASURYYIELD", "columns": "SOLAR_DATE," + field, "source": "WEB",
            "sortColumns": "SOLAR_DATE", "sortTypes": "-1", "filter": f"(SOLAR_DATE>='{session - timedelta(days=14)}')",
        })
        for row in rows:
            end, rate = _date(row.get("SOLAR_DATE")), _number(row.get(field))
            if end and 0 <= (session - end).days <= 14 and rate is not None:
                return rate / 100, end
    raise ValueError(f"{currency} 10 年国债收益率不可用")


def _sina_weekly(symbol):
    rows = _get(SINA_WEEKLY, params={"symbol": symbol, "scale": 1200, "ma": "no", "datalen": 164}).json()
    factors = []
    if symbol != BENCHMARKS["A"][1]:
        text = _get(f"https://finance.sina.com.cn/realstock/company/{symbol}/qfq.js").text
        name, _, raw = text.partition("=")
        if name.strip() != f"var {symbol}qfq":
            raise ValueError("复权因子代码不符")
        payload, _ = json.JSONDecoder().raw_decode(raw.lstrip())
        factors = sorted(((date.fromisoformat(r["d"]), float(r["f"])) for r in payload["data"]), reverse=True)
        if not factors or len(factors) != int(payload["total"]) or not all(0 < f < 1e9 for _, f in factors):
            raise ValueError("复权因子不完整")
    points = []
    for item in rows:
        end = date.fromisoformat(item["day"])
        factor = next((f for d, f in factors if d <= end), None) if factors else 1
        if factor:
            points.append((end, float(item["close"]) / factor))
    return points, "新浪财经 · 前复权周线" if factors else "新浪财经 · 指数周线"


def _foreign_weekly(symbol):
    if symbol.startswith("hk"):
        ticker = f"{int(symbol[2:]):04d}.HK"
    else:
        ticker = symbol.removeprefix("us").replace(".", "-")
    response = _get(YAHOO_WEEKLY + ticker, params={"range": "3y", "interval": "1wk"},
                    headers={"User-Agent": "Mozilla/5.0"}).json()["chart"]["result"][0]
    if response["meta"]["symbol"] != ticker:
        raise ValueError("周线股票代码不符")
    zone = ZoneInfo(response["meta"]["exchangeTimezoneName"])
    closes = response["indicators"]["adjclose"][0]["adjclose"]
    points = []
    for stamp, close in zip(response["timestamp"], closes, strict=True):
        start = datetime.fromtimestamp(stamp, zone).date()
        # Provider timestamps label the week, not necessarily its last trading day.
        week = start + timedelta(days=4 - start.weekday())
        points.append((week, _number(close)))
    return points, f"Yahoo Finance · {ticker} 复权周线（周五标记）"


def weekly(symbol, session):
    start_of_week = session - timedelta(days=session.weekday())
    if symbol.startswith(("sh", "sz", "bj")):
        points, basis = _sina_weekly(symbol)
    else:
        points, basis = _foreign_weekly(symbol)
    prices = {}
    for end, close in points:
        if end and close and 0 < close < 1e12 and 0 < (start_of_week - end).days <= 3 * 366:
            if end in prices:
                raise ValueError("周线日期重复")
            prices[end] = close
    if not prices or (session - max(prices)).days > 21:
        raise ValueError("周线缺失或过期")
    return prices, basis


def regression(pairs):
    x = [r[3] for r in pairs]
    y = [r[2] for r in pairs]
    vx, vy = variance(x), variance(y)
    if vx <= 0 or vy <= 0:
        return None, None
    cov = covariance(x, y)
    return cov / vx, min(1.0, cov**2 / (vx * vy))


def risk_windows(risk):
    for count in dict.fromkeys((len(risk.returns), 104, 52)):
        if count <= len(risk.returns):
            pairs = risk.returns[-count:]
            beta, r2 = regression(pairs)
            cost = risk.rate + beta * risk.premium if beta is not None else None
            yield count, pairs[0][0], pairs[-1][1], beta, r2, cost


def matched_returns(stock, market):
    matches = []
    dates = sorted(market)
    for start, end in zip(dates, dates[1:]):
        if start not in stock or end not in stock or not 3 <= (end - start).days <= 11:
            continue
        change = stock[end] / stock[start] - 1
        if abs(change) <= 0.5:
            matches.append((start, end, change, market[end] / market[start] - 1))
    if len(matches) < 104:
        raise ValueError(f"有效配对周收益不足 104 期（{len(matches)}）")
    beta, _ = regression(matches)
    if beta is None:
        raise ValueError("周收益无波动")
    return beta, tuple(matches)


def risk_inputs(market, currency, session):
    name, benchmark = BENCHMARKS[market]
    country = COUNTRIES[market]
    data = premiums(session)
    if country not in data:
        raise ValueError(f"Damodaran 报表缺少 {country} 的有效市场风险溢价")
    premium, premium_date = data[country]
    rate, rate_date = treasury(currency, session)
    prices, _ = weekly(benchmark, session)
    return name, prices, rate, rate_date, premium, premium_date


def fetch_risk(symbol, session, inputs):
    name, benchmark, rate, rate_date, premium, premium_date = inputs
    try:
        prices, basis = weekly(symbol, session)
        beta, pairs = matched_returns(prices, benchmark)
        return Risk(name, symbol, basis, rate, rate_date, premium, premium_date, beta, pairs)
    except (ValueError, TypeError, KeyError, IndexError, OSError, requests.RequestException) as exc:
        return str(exc)
