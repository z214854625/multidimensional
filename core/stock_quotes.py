"""Single-stock, unadjusted quotes with provider timestamps."""

import csv
from datetime import datetime, timedelta, timezone
import math
import re

import requests


CHINA_TZ = timezone(timedelta(hours=8))
REQUEST_TIMEOUT = 8


def sina_symbol(code):
    if code.startswith("92"):
        return "bj" + code
    if code.startswith(("6", "9")):
        return "sh" + code
    if code.startswith(("0", "3")):
        return "sz" + code
    if code.startswith(("4", "8")):
        return "bj" + code
    raise ValueError(f"Unsupported A-share code: {code}")


def _number(value, positive=False):
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError("Invalid quote number")
    return result


def _quote_time(value):
    if value.year < 1990 or value > datetime.now(CHINA_TZ) + timedelta(minutes=5):
        raise ValueError("Invalid provider quote time")
    return value.isoformat(timespec="seconds")


def parse_eastmoney(payload, code):
    data = payload.get("data")
    if payload.get("rc") != 0 or not isinstance(data, dict) or data.get("f57") != code:
        raise ValueError("Eastmoney quote identity mismatch or empty response")
    price = _number(data["f43"], positive=True)
    previous = _number(data["f60"], positive=True)
    timestamp = datetime.fromtimestamp(_number(data["f86"], positive=True), CHINA_TZ)
    return {
        "code": code, "name": str(data.get("f58", "")),
        "latest_price": price, "change_pct": round((price / previous - 1) * 100, 2),
        "quote_time": _quote_time(timestamp), "source": "Eastmoney",
        "quote_kind": "quote", "price_adjust": "",
    }


def parse_sina(text, code):
    symbol = sina_symbol(code)
    match = re.fullmatch(r'\s*var hq_str_' + re.escape(symbol) + r'="([^"]*)";\s*', text)
    if match is None:
        raise ValueError("Sina quote identity/envelope mismatch")
    fields = next(csv.reader([match.group(1)]))
    if len(fields) < 32:
        raise ValueError("Incomplete Sina quote")
    price, previous = _number(fields[3], True), _number(fields[2], True)
    timestamp = datetime.strptime(fields[30] + " " + fields[31], "%Y-%m-%d %H:%M:%S")
    return {
        "code": code, "name": fields[0],
        "latest_price": price, "change_pct": round((price / previous - 1) * 100, 2),
        "quote_time": _quote_time(timestamp.replace(tzinfo=CHINA_TZ)), "source": "Sina",
        "quote_kind": "quote", "price_adjust": "",
    }


def fetch_a_quote(code):
    if not re.fullmatch(r"\d{6}", code):
        raise ValueError("A-share code must contain six digits")
    errors = []
    try:
        exchange = "1" if sina_symbol(code).startswith("sh") else "0"
        response = requests.get(
            "https://push2.eastmoney.com/api/qt/stock/get",
            params={
                "secid": f"{exchange}.{code}", "fields": "f43,f57,f58,f60,f86",
                "fltt": "2", "invt": "2",
            },
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        return parse_eastmoney(response.json(), code)
    except (requests.RequestException, ValueError, TypeError, KeyError, OverflowError, OSError) as exc:
        errors.append(f"Eastmoney: {exc}")
    try:
        response = requests.get(
            "https://hq.sinajs.cn/list=" + sina_symbol(code),
            headers={"Referer": "https://finance.sina.com.cn/"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        return parse_sina(response.content.decode("gbk"), code)
    except (requests.RequestException, ValueError, TypeError, KeyError, OverflowError, OSError) as exc:
        errors.append(f"Sina: {exc}")
    raise RuntimeError("; ".join(errors))
