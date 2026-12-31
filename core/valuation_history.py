"""Batched financial history for the valuation screen, in reporting currency."""

from collections import defaultdict
from datetime import date, timedelta
from math import isclose, prod
import re

from core.valuation_estimates import FinancialHistory, Period
from core.valuation_market import _EM, _EM_A, _date, _em_pages, _number


_FINANCE_CASH = (("DEPOSIT_INTERBANK_ADD", 1), ("LOAN_PBC_ADD", 1), ("BORROW_FUND_ADD", 1),
                 ("PBC_INTERBANK_ADD", -1), ("LOAN_ADVANCE_REDUCE", 1), ("LOAN_ADVANCE_ADD", -1),
                 ("RECEIVE_INTEREST_COMMISSION", 1), ("PAY_INTEREST_COMMISSION", -1))


def _rows(name, codes, since, columns, extra="", *, items=False):
    if not codes or not all(re.fullmatch(r"[A-Z0-9_.]{1,16}", code) for code in codes):
        raise ValueError("历史财报证券代码无效")
    codes_sql = ",".join(f'"{code}"' for code in codes)
    web = name == "RPT_SHAREBONUS_DET"
    source = "WEB" if web else "HSF10" if name.startswith("RPT_F10") else "SECURITIES"
    return _em_pages(_EM_A if web else _EM, {
        "source": source, "reportName": name, "columns": "SECURITY_CODE,REPORT_DATE," + columns,
        "filter": f"(SECURITY_CODE in ({codes_sql}))(REPORT_DATE>='{since}')" + extra,
        "sortColumns": "SECURITY_CODE,REPORT_DATE" + (",STD_ITEM_CODE" if items else ""),
        "sortTypes": "1,-1" + (",1" if items else ""),
    })


def _eligible(row, day):
    end, notice = _date(row.get("REPORT_DATE")), _date(row.get("NOTICE_DATE"))
    if end is None or notice is None or not end <= notice <= day:
        return False
    updated = _date(row.get("UPDATE_DATE"))
    return (not updated or updated <= day) and row.get("CURRENCY") == "CNY"


def _share_events(dividends, changes, day):
    factors, capital, uncertain = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    distributions = defaultdict(set)

    def record(table, when, value):
        # Conflicting disclosures for the same day are not ordered by API response.
        if when in table and (table[when] is None or value is None or
                             not isclose(table[when], value, rel_tol=1e-8)):
            table[when] = None
        else:
            table[when] = value

    for row in dividends:
        code = row["SECURITY_CODE"]
        ex, notice = _date(row.get("EX_DIVIDEND_DATE")), _date(row.get("NOTICE_DATE"))
        if not ex or not notice or not notice <= ex <= day or row.get("ASSIGN_PROGRESS") != "实施分配":
            continue
        ratio = _number(row.get("BONUS_IT_RATIO"))
        if ratio is None:
            ratio = _sum_known(row, "BONUS_RATIO", "IT_RATIO")
        if ratio and ratio > 0:
            factor = 1 + ratio / 10
            distributions[code].add(ex)
            record(factors[code], ex, factor)
            shares = _number(row.get("TOTAL_SHARES"))
            if shares and shares > 0:
                record(capital[code], ex, shares * factor)
    for row in changes:
        code = row["SECURITY_CODE"]
        end, notice = _date(row.get("END_DATE")), _date(row.get("NOTICE_DATE"))
        shares, delta = _number(row.get("TOTAL_SHARES")), _number(row.get("TOTAL_SHARES_CHANGE"))
        if not end or not notice or notice > day or end > day or not shares or shares <= 0:
            continue
        record(capital[code], end, shares)
        reason = str(row.get("CHANGE_REASON") or "")
        if ("回购" in reason or "库存股" in reason) and (delta is None or delta >= 0):
            uncertain[code][end] = "回购或库存股未核实注销"
        split = any(s in reason for s in ("拆股", "拆细", "合股", "缩股", "股份分拆", "股份合并"))
        bonus = any(s in reason for s in ("转增股上市", "送股上市", "送红股"))
        if split or bonus:
            factor = shares / (shares - delta) if delta and shares > delta else None
            # The same bonus can be reported at both the ex-date and listing date.
            linked = [d for d in distributions[code] if abs((end - d).days) <= 15]
            if bonus and len(linked) == 1:
                ex = linked[0]
                if factor is not None:
                    record(factors[code], ex, factor)
                record(capital[code], ex, shares)
            else:
                record(factors[code], end, factor)
        else:
            # A quarter-end aggregate does not tell when options were exercised.
            snapshot = end.month in (3, 6, 9, 12) and (end + timedelta(days=1)).month != end.month
            effective = any(s in reason for s in ("上市", "注销", "登记", "拆股", "合并"))
            if snapshot and (delta is None or delta != 0) and not effective:
                uncertain[code].setdefault(end, "仅有期末股本，变动生效日不明")
    return factors, capital, uncertain


def _capital_basis(end, events, capital, uncertain):
    start = date(end.year, 1, 1)
    anchor = max((d for d in capital if d <= start), default=None)
    if anchor is None:
        return None, "缺期初股本"
    if any(d <= end and reason == "回购或库存股未核实注销" for d, reason in uncertain.items()):
        return None, "回购库存股口径未核实"
    snapshots = [anchor, *sorted(d for d in capital if start < d <= end)]
    if any(capital[d] is None for d in snapshots):
        return None, "同日股本记录冲突"
    if any(d > anchor and f is None for d, f in events.items()):
        return None, "送转拆并比例冲突或缺失"
    shares = [capital[d] * prod(f for ex, f in events.items() if ex > d) for d in snapshots]
    for i, d in enumerate(snapshots[1:], 1):
        if d in uncertain and not isclose(shares[i], shares[i - 1], rel_tol=1e-9):
            return None, uncertain[d]
    if all(isclose(n, shares[0], rel_tol=1e-8) for n in shares):
        return shares[-1], f"东财股本变动 · 同期稳定总股本（锚点 {anchor}，统一送转口径）"
    stops = [start, *snapshots[1:], end + timedelta(days=1)]
    weighted = sum(n * (b - a).days for n, a, b in zip(shares, stops, stops[1:]))
    return weighted / (stops[-1] - start).days, f"东财股本变动 · 按有效日加权（锚点 {anchor}，{len(shares)} 段）"


def _share_basis(row, end, events, capital):
    # Published EPS can already incorporate zero, some, or all subsequent splits.
    # Compare possible restatement dates to contemporaneous capital, never today's shares.
    candidates = []
    for profit, eps, label in (("KCFJCXSYJLR", "EPSKCJB", "扣非"), ("PARENTNETPROFIT", "EPSJB", "归母")):
        n, e = _number(row.get(profit)), _number(row.get(eps))
        if n and e and n / e > 0:
            candidates.append((n / e, label))
    if not candidates:
        return None, None, "无可比利润与 EPS"
    future = sorted((d, f) for d, f in events.items() if d > end)
    if not future:
        value, label = candidates[0]
        return value, 1.0, f"{label}利润 / 同口径 EPS（估）"
    if any(not f for _, f in future):
        return None, None, "送转拆并比例不明，剔除"
    previous = max((d for d in capital if d <= end), default=None)
    if previous and capital[previous]:
        reference = capital[previous]
    elif not previous and capital.get(future[0][0]):
        reference = capital[future[0][0]] / future[0][1]
    else:
        return None, None, "缺同期股本，无法核验追溯口径"
    factors = [1.0]
    for _, factor in future:
        factors.append(factors[-1] * factor)
    changes = "、".join(f"{d} ×{f:g}" for d, f in future)
    for value, label in candidates:
        matches = [f for f in factors if isclose(value / f, reference, rel_tol=0.03)]
        if len(matches) == 1:
            multiplier = factors[-1] / matches[0]
            return value, multiplier, (f"{label}反推（估）；股本参照 {reference:,.0f}；{changes}；"
                                       f"原值已含 ×{matches[0]:g}，补调 ×{multiplier:g}")
    return None, None, f"{changes}；追溯口径无法唯一匹配同期股本，剔除"


def _dividends(rows, day, events):
    """Aggregate implemented regular distributions by attributable year, not ex-date."""
    plans = defaultdict(dict)
    incomplete = set()
    for row in rows:
        end, notice, ex = (_date(row.get(k)) for k in ("REPORT_DATE", "NOTICE_DATE", "EX_DIVIDEND_DATE"))
        if not end or not notice or notice > day or end > day:
            continue
        key = row["SECURITY_CODE"], end.year
        text = str(row.get("IMPL_PLAN_PROFILE") or "")
        if "特别" in text or "特殊" in text:
            continue
        if row.get("ASSIGN_PROGRESS") != "实施分配" or not ex or not notice <= ex <= day:
            if _number(row.get("PRETAX_BONUS_RMB")):
                incomplete.add(key)
            continue
        ten, shares = _number(row.get("PRETAX_BONUS_RMB")), _number(row.get("TOTAL_SHARES"))
        if ten is None or ten < 0 or not shares or shares < 0:
            incomplete.add(key)
            continue
        adjustments = [f for d, f in events[key[0]].items() if d >= ex]
        dps = ten / 10 / prod(adjustments) if all(adjustments) else None
        plan = ten * shares / 10, dps, f"{end} 除息 {ex}：{ten:g} × {shares:,.0f} / 10"
        if ex in plans[key] and plans[key][ex] != plan:
            incomplete.add(key)
        plans[key][ex] = plan
    return {key: (sum(r[0] for r in table.values()),
                  sum(r[1] for r in table.values()) if all(r[1] is not None for r in table.values()) else None,
                  "；".join(r[2] for r in table.values()))
            for key, table in plans.items() if key not in incomplete}


def _sum_known(row, *fields):
    values = [_number(row.get(k)) for k in fields]
    return sum(v for v in values if v is not None) if any(v is not None for v in values) else None


def _cash_inputs(cash):
    dep = _sum_known(cash, "FA_IR_DEPR", "IA_AMORTIZE", "LPE_AMORTIZE", "USERIGHT_ASSET_AMORTIZE")
    work = [_number(cash.get(k)) for k in ("INVENTORY_REDUCE", "OPERATE_RECE_REDUCE", "OPERATE_PAYABLE_ADD")]
    loans = _sum_known(cash, "RECEIVE_LOAN_CASH", "ISSUE_BOND")
    paid = _number(cash.get("PAY_DEBT_CASH"))
    return {
        "depreciation": dep if _number(cash.get("FA_IR_DEPR")) is not None else None,
        "working_capital": -sum(work) if None not in work else None,
        "borrowing": loans - paid if loans is not None and paid is not None else None,
    }


def parse_a_history(main, balance, cash, dividends, day, changes=(), income=()):
    def eligible_rows(rows):
        return {(r["SECURITY_CODE"], _date(r["REPORT_DATE"])): r for r in rows if _eligible(r, day)}

    events, capital, uncertain = _share_events(dividends, changes, day)
    equities, budgets, incomes = map(eligible_rows, (balance, cash, income))
    paid = _dividends(dividends, day, events)
    periods = defaultdict(list)
    for row in main:
        if not _eligible(row, day):
            continue
        code, end = row["SECURITY_CODE"], _date(row["REPORT_DATE"])
        if (end.month, end.day) not in ((3, 31), (6, 30), (9, 30), (12, 31)):
            continue
        dividend, dps, basis = paid.get((code, end.year), (None, None, "")) if end.month == 12 else (None, None, "")
        shares, factor, origin = _share_basis(row, end, events[code], capital[code])
        total, capital_basis = _capital_basis(end, events[code], capital[code], uncertain[code])
        origin = f"{capital_basis}；{origin if total is None else '反推仅用于核对'}"
        budget = budgets.get((code, end), {})
        profit = incomes.get((code, end), {})
        consolidated = _number(profit.get("NETPROFIT"))
        if consolidated is None:
            consolidated = _number(budget.get("NETPROFIT"))
        minority = _number(profit.get("MINORITY_INTEREST"))
        parent = _number(row.get("PARENTNETPROFIT"))
        if (minority is None and consolidated is not None and parent is not None
                and _number(profit.get("PARENT_NETPROFIT")) == parent):
            minority = consolidated - parent
        finance = tuple((key, sign * value if (value := _number(budget.get(key))) is not None else None)
                        for key, sign in _FINANCE_CASH)
        periods[code].append(Period(
            end, _date(row["NOTICE_DATE"]), end.month // 3, _number(row.get("TOTALOPERATEREVE")),
            parent, _number(row.get("KCFJCXSYJLR")), _number(row.get("EPSJB")),
            updated=_date(row.get("UPDATE_DATE")),
            equity=_number(equities.get((code, end), {}).get("TOTAL_PARENT_EQUITY")),
            inferred_shares=shares, share_factor=factor, share_basis=origin, recurring_eps=_number(row.get("EPSKCJB")),
            dps=dps, capital_shares=total, consolidated_profit=consolidated,
            minority_profit=minority, financial_cash=finance,
            paid=dividend, dividend_basis=basis, operating=_number(row.get("NETCASH_OPERATE_PK")),
            capex=_number(budget.get("CONSTRUCT_LONG_ASSET")), acquisitions=_number(budget.get("OBTAIN_SUBSIDIARY_OTHER")),
            roe=_number(row.get("ROEJQ")), roic=_number(row.get("ROIC")), **_cash_inputs(budget),
        ))
    return dict(periods)


def _market_pe(codes, day):
    # One fixed weekday per completed month, plus the quote date; no future or stale replay.
    month = day.replace(day=1)
    dates = {day}
    for _ in range(36):
        end = month - timedelta(days=1)
        dates.add(end - timedelta(days=(end.weekday() - 4) % 7))
        month = end.replace(day=1)
    codes_sql = ",".join(f'"{code}"' for code in codes)
    dates_sql = ",".join(f"'{when}'" for when in sorted(dates))
    rows = _em_pages(_EM_A, {
        "source": "WEB", "reportName": "RPT_VALUEANALYSIS_DET",
        "columns": "SECURITY_CODE,TRADE_DATE,PE_TTM",
        "filter": f"(SECURITY_CODE in ({codes_sql}))(TRADE_DATE in ({dates_sql}))",
        "sortColumns": "SECURITY_CODE,TRADE_DATE", "sortTypes": "1,-1",
    })
    observed = defaultdict(dict)
    for row in rows:
        code, when = row["SECURITY_CODE"], _date(row.get("TRADE_DATE"))
        pe = _number(row.get("PE_TTM"))
        if code in codes and when in dates and pe is not None:
            table = observed[code]
            table[when] = pe if table.get(when, pe) == pe else None
    return {code: tuple(sorted((when, pe) for when, pe in table.items() if pe is not None))
            for code, table in observed.items()}


def _a_history(codes, day, since):
    common = "NOTICE_DATE,UPDATE_DATE,CURRENCY,"
    annual = '(REPORT_TYPE="年报")'
    main = _rows("RPT_F10_FINANCE_MAINFINADATA", codes, since, common +
                 "TOTALOPERATEREVE,PARENTNETPROFIT,KCFJCXSYJLR,EPSJB,EPSKCJB,ROEJQ,ROIC,NETCASH_OPERATE_PK")
    balance = _rows("RPT_F10_FINANCE_GBALANCE", codes, since, common + "TOTAL_PARENT_EQUITY", annual)
    cash = _rows("RPT_F10_FINANCE_GCASHFLOW", codes, since, common +
                 "CONSTRUCT_LONG_ASSET,OBTAIN_SUBSIDIARY_OTHER,FA_IR_DEPR,IA_AMORTIZE,LPE_AMORTIZE,"
                 "USERIGHT_ASSET_AMORTIZE,INVENTORY_REDUCE,OPERATE_RECE_REDUCE,OPERATE_PAYABLE_ADD,"
                 "RECEIVE_LOAN_CASH,ISSUE_BOND,PAY_DEBT_CASH,NETPROFIT," + ",".join(key for key, _ in _FINANCE_CASH))
    dividends = _rows("RPT_SHAREBONUS_DET", codes, since,
                      "NOTICE_DATE,EX_DIVIDEND_DATE,ASSIGN_PROGRESS,IMPL_PLAN_PROFILE,PRETAX_BONUS_RMB,"
                      "TOTAL_SHARES,BONUS_IT_RATIO,BONUS_RATIO,IT_RATIO")
    codes_sql = ",".join(f'"{code}"' for code in codes)
    changes = _em_pages(_EM, {
        "source": "HSF10", "reportName": "RPT_F10_EH_EQUITY",
        "columns": "SECURITY_CODE,END_DATE,NOTICE_DATE,CHANGE_REASON,TOTAL_SHARES,TOTAL_SHARES_CHANGE",
        "filter": f"(SECURITY_CODE in ({codes_sql}))(END_DATE>='{since}')",
        "sortColumns": "SECURITY_CODE,END_DATE", "sortTypes": "1,-1",
    })
    # Supplementary sources can fail without discarding the financial statement snapshot.
    notes = []
    try:
        income = _rows("RPT_F10_FINANCE_GINCOME", codes, date(day.year - 6, 1, 1), common +
                       "NETPROFIT,PARENT_NETPROFIT,MINORITY_INTEREST")
    except (ValueError, KeyError, TypeError, OSError):
        income = ()
        notes.append("合并利润表补取失败，现金归属口径待核验。")
    try:
        multiples = _market_pe(codes, day)
    except (ValueError, KeyError, TypeError, OSError):
        multiples = {}
        notes.append("历史市场 PE 补取失败；仍可计算独立固定倍数对照。")
    periods = parse_a_history(main, balance, cash, dividends, day, changes, income)
    return {code: FinancialHistory(tuple(rows), multiples.get(code, ()), tuple(notes))
            for code, rows in periods.items()}


def _foreign_key(row):
    code = row["SECURITY_CODE"].replace("_", ".")
    if row["SECUCODE"].rsplit(".", 1)[0].replace("_", ".") != code:
        return None
    return code, _date(row["REPORT_DATE"])


def parse_foreign_history(market, main, items, day, currencies):
    hk = market == "HK"
    fields = defaultdict(dict)
    for row in items:
        key = _foreign_key(row)
        currency = row.get("CURRENCY_CODE" if hk else "CURRENCY_ABBR")
        if key and currency and currency == currencies.get(key[0]):
            fields[key][row["STD_ITEM_CODE"]] = _number(row.get("AMOUNT"))
    periods = defaultdict(list)
    for row in main:
        key = _foreign_key(row)
        if not key or not key[1] or key[1] > day:
            continue
        code, end = key
        notice = _date(row.get("NOTICE_DATE"))
        if not hk and (not notice or not end <= notice <= day or row.get("CURRENCY_ABBR") != "USD"):
            continue
        quarter = {"001": 4, "002": 2, "003": 1, "004": 3}.get(row.get("DATE_TYPE_CODE"))
        start = _date(row.get("START_DATE"))
        if not quarter or not start or abs((end - start).days + 1 - quarter * 91.3125) > 22:
            continue
        data = fields.get(key, {})
        net = _number(row.get("HOLDER_PROFIT" if hk else "PARENT_HOLDER_NETPROFIT"))
        eps = _number(row.get("DILUTED_EPS"))
        if eps is None:
            eps = _number(row.get("BASIC_EPS"))
        if hk and not any(data.get(k) == eps and eps is not None for k in ("004027003", "004027002")):
            # HK indicators give listing currency rather than reporting currency.
            continue
        dividend = data.get("007004" if hk else "007005")
        capex = data.get("005005" if hk else "005002")
        periods[code].append(Period(
            end, notice, quarter, _number(row.get("OPERATE_INCOME")), net, net, eps,
            equity=_number(row.get("TOTAL_PARENT_EQUITY")) if hk else data.get("004013999"),
            paid=-dividend if dividend is not None and dividend <= 0 else None,
            dividend_basis="现金流量表 · 当年实付股息" if dividend is not None else "",
            operating=_number(row.get("NETCASH_OPERATE")) if hk else data.get("003999"),
            capex=-capex if capex is not None and capex <= 0 else None,
            acquisitions=abs(data["005009"]) if hk and data.get("005009") is not None else None,
            roe=_number(row.get("ROE_AVG")), roic=_number(row.get("ROIC_YEARLY")),
        ))
    return dict(periods)


def _foreign_history(market, codes, day, since, currencies):
    hk = market == "HK"
    annual = '(DATE_TYPE_CODE="001")'
    all_periods = '(DATE_TYPE_CODE in ("001","002","003","004"))'
    common = "SECUCODE,START_DATE,DATE_TYPE_CODE,OPERATE_INCOME,DILUTED_EPS,BASIC_EPS,ROE_AVG,"
    if hk:
        main = _rows("RPT_HKF10_FN_MAININDICATOR", codes, since, common +
                     "HOLDER_PROFIT,ROIC_YEARLY,NETCASH_OPERATE,TOTAL_PARENT_EQUITY", all_periods)
        fields = "SECUCODE,CURRENCY_CODE,STD_ITEM_CODE,AMOUNT"
        items = _rows("RPT_HKF10_FN_INCOME", codes, since, fields,
                      all_periods + '(STD_ITEM_CODE in ("004027002","004027003"))', items=True)
        items += _rows("RPT_HKSK_FN_CASHFLOW", codes, since, fields,
                       all_periods + '(STD_ITEM_CODE in ("007004","005005","005009"))', items=True)
    else:
        main = _rows("RPT_USF10_FN_GMAININDICATOR", codes, since, common +
                     "NOTICE_DATE,CURRENCY_ABBR,PARENT_HOLDER_NETPROFIT", all_periods)
        fields = "SECUCODE,CURRENCY_ABBR,STD_ITEM_CODE,AMOUNT"
        items = _rows("RPT_USF10_FN_BALANCE", codes, since, fields,
                      annual + '(STD_ITEM_CODE="004013999")', items=True)
        items += _rows("RPT_USSK_FN_CASHFLOW", codes, since, fields,
                       all_periods + '(STD_ITEM_CODE in ("007005","003999","005002"))', items=True)
    return parse_foreign_history(market, main, items, day, currencies)


def fetch_periods(market, securities, day):
    """Fetch one batch of financial history as of the quote date."""
    currencies = dict(securities)
    codes = tuple(currencies)
    since = date(day.year - 11, 1, 1)
    if market == "A":
        return _a_history(codes, day, since)
    return _foreign_history(market, codes, day, since, currencies)
