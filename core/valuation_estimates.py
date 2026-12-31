"""Point-in-time inputs and reproducible, company-specific screening estimates."""

from dataclasses import dataclass, replace
from datetime import date
from math import isfinite
from statistics import fmean, median

import numpy as np

from core.stock_valuation import PERPETUAL_GROWTH, SCENARIOS, finite
from core.valuation_quality import financial_checks, structure_alerts
from core.valuation_forecast import Coverage, Drivers, WorkingCapital, coverage_windows, starting_point


PARAMETERS = (*SCENARIOS, "payout", "cost", "new_return")
PARAMETER_NAMES = {
    "base": "基准 EPS 年增", "repair": "持续修复 EPS 年增",
    "conservative": "保守 EPS 年增", "stress": "压力 EPS 年增",
    "payout": "派息率", "cost": "股权资本成本 k", "new_return": "稳定期新增股权投资回报率 R",
}


@dataclass(frozen=True)
class Period:
    end: date
    announced: date | None
    quarter: int
    revenue: float | None
    net: float | None
    recurring: float | None
    eps: float | None
    equity: float | None = None
    paid: float | None = None
    operating: float | None = None
    capex: float | None = None
    acquisitions: float | None = None
    roe: float | None = None
    roic: float | None = None
    dividend_basis: str = ""
    depreciation: float | None = None
    working_capital: float | None = None
    borrowing: float | None = None
    dps: float | None = None
    recurring_eps: float | None = None
    inferred_shares: float | None = None
    share_factor: float | None = 1.0
    share_basis: str = ""
    verified_shares: float | None = None
    share_source: str = ""
    capital_shares: float | None = None
    consolidated_profit: float | None = None
    minority_profit: float | None = None
    financial_cash: tuple[tuple[str, float | None], ...] = ()
    updated: date | None = None

    @property
    def shares(self):
        if self.verified_shares is not None:
            return self.verified_shares if self.verified_shares > 0 else None
        return self.capital_shares if self.capital_shares is not None else self.implied_shares

    @property
    def implied_shares(self):
        if self.share_factor is None:
            return None
        if self.inferred_shares is not None:
            return self.inferred_shares * self.share_factor
        if self.net and self.eps and self.net / self.eps > 0:
            return self.net / self.eps * self.share_factor
        return None

    @property
    def share_gap(self):
        if ((self.verified_shares or self.capital_shares) and self.shares and self.implied_shares):
            return self.implied_shares / self.shares - 1
        return None

    @property
    def financial_net(self):
        if self.financial_cash and all(value is not None for _, value in self.financial_cash):
            return sum(value for _, value in self.financial_cash)
        return None

    @property
    def adjusted_operating(self):
        if self.operating is None or self.financial_net is None:
            return self.operating
        # Never infer better operating cash generation from removing a financial cash outflow.
        return self.operating - max(0, self.financial_net)

    @property
    def net_investment(self):
        if None in (self.capex, self.depreciation, self.working_capital, self.borrowing):
            return None
        return self.capex - self.depreciation + self.working_capital - self.borrowing


@dataclass(frozen=True)
class FinancialHistory:
    periods: tuple[Period, ...]
    market_pe: tuple[tuple[date, float], ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Rolling:
    end: date
    profit: float | None
    revenue: float | None
    shares: float | None
    growth: float | None = None
    excluded: str = ""
    sales_growth: float | None = None
    unit_sales_growth: float | None = None
    profit_growth: float | None = None
    net: float | None = None

    @property
    def eps(self):
        return self.profit / self.shares if self.shares and self.profit is not None else None

    @property
    def margin(self):
        return self.profit / self.revenue if self.revenue and self.profit is not None else None


@dataclass(frozen=True)
class Investment:
    end: date
    increase: float | None
    cash: float | None
    equity: float | None
    rate: float | None
    excluded: str
    before_borrowing: float | None = None


@dataclass(frozen=True)
class Risk:
    benchmark: str
    symbol: str
    basis: str
    rate: float
    rate_date: date
    premium: float
    premium_date: date
    beta: float
    # Matched weekly observations retained so detail never requests a new series.
    returns: tuple[tuple[date, date, float, float], ...]

    @property
    def cost(self):
        return self.rate + self.beta * self.premium


@dataclass(frozen=True)
class Estimate:
    periods: tuple[Period, ...]
    rolling: tuple[Rolling, ...]
    years: tuple[Period, ...]
    investments: tuple[Investment, ...]
    values: dict[str, float]
    reasons: dict[str, str]
    notes: tuple[str, ...]
    drivers: Drivers
    coverage: tuple[Coverage, ...]
    horizon: int
    risk: Risk | None = None
    market_pe: tuple[tuple[date, float], ...] = ()
    history_notes: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()
    quality_notes: tuple[str, ...] = ()
    critical_share_gap: float | None = None

    def missing(self, overrides):
        # R follows the effective k unless independently specified; repair is optional.
        return [key for key in PARAMETERS if key not in ("repair", "new_return")
                and key not in self.drivers.demand and key not in self.values and key not in overrides]

    def resolve(self, overrides):
        rates = {**self.values, **overrides}
        if "cost" in rates and "new_return" not in overrides:
            rates["new_return"] = rates["cost"]
        if "payout" not in rates:
            return rates, {}
        plans = self.drivers.project(self.horizon, rates["payout"], overrides)
        for key, rows in plans.items():
            if key not in overrides:
                rates[key] = (rows[-1].eps / self.drivers.outlook.paths[key].eps) ** (1 / self.horizon) - 1
        if "repair" in plans and "base" in plans and all(
            abs(a.eps / b.eps - 1) < 1e-10 for a, b in zip(plans["repair"], plans["base"])
        ):
            del plans["repair"], rates["repair"]
        return rates, plans

    def verify_shares(self, corrections, annual_end, session):
        records = []
        for row in self.periods:
            shares, source = corrections.get(row.end, (None, ""))
            if shares is not None:
                shares = finite(shares, "核实加权股数", minimum=0, strict=True)
                if not source.strip():
                    raise ValueError(f"{row.end} 请填写核实股数的披露来源")
            records.append(replace(row, verified_shares=shares, share_source=source.strip() if shares else ""))
        return estimate(FinancialHistory(tuple(records), self.market_pe, self.history_notes), annual_end, session,
                        self.horizon, self.risk or self.reasons["cost"],
                        dividend_growth_cap=self.drivers.dividend_growth_cap, evidence=self.drivers.outlook.evidence)

    def verify_start(self, evidence, annual_end, session):
        return estimate(FinancialHistory(self.periods, self.market_pe, self.history_notes), annual_end, session,
                        self.horizon, self.risk or self.reasons["cost"],
                        dividend_growth_cap=self.drivers.dividend_growth_cap, evidence=evidence)

    def with_risk(self, risk, session):
        values, reasons = dict(self.values), dict(self.reasons)
        if not isinstance(risk, Risk):
            reasons["cost"] = str(risk)
            return replace(self, reasons=reasons)
        if (risk.rate_date > session or risk.premium_date > session or len(risk.returns) < 104
                or any(end > session for _, end, _, _ in risk.returns)):
            return self
        reasons["cost"] = f"{risk.rate:.4%} + β {risk.beta:.6f} × {risk.premium:.4%}"
        if isfinite(risk.cost) and PERPETUAL_GROWTH < risk.cost <= 1:
            values["cost"] = risk.cost
            values["new_return"] = risk.cost
        else:
            reasons["cost"] += "；k 不在 (1%, 100%] 内"
        return replace(self, risk=risk, values=values, reasons=reasons)

    def statistics(self, key):
        if key in SCENARIOS:
            samples = [p.growth for p in self.rolling if p.growth is not None]
        elif key == "payout":
            samples = [y.paid / y.recurring for y in self.years if y.paid is not None and y.recurring > 0]
        elif key == "new_return":
            samples = [i.rate for i in self.investments if i.rate is not None]
        else:
            samples = []
        if not samples:
            return None, None, 0
        return fmean(samples), median(samples), len(samples)


def _ttm(periods, index):
    row = periods[index]
    if row.quarter == 4:
        parts = [(index, row, 1)]
    else:
        annual, prior = periods.get(index - row.quarter), periods.get(index - 4)
        if not annual or not prior:
            return None
        parts = [(index, row, 1), (index - row.quarter, annual, 1), (index - 4, prior, -1)]
    def total(field):
        values = [(getattr(item, field), sign) for _, item, sign in parts]
        if all(value is not None for value, _ in values):
            return sum(value * sign for value, sign in values)

    revenue = total("revenue")
    result = Rolling(row.end, total("recurring"), revenue, None, net=total("net"))
    if not row.shares or any(not item.shares or abs(item.shares / row.shares - 1) > 0.35 for _, item, _ in parts):
        return result
    days = [(item.end - previous.end).days if (previous := periods.get(i - item.quarter)) else 0
            for i, item, _ in parts]
    weights = days if all(d > 0 for d in days) else [item.quarter for _, item, _ in parts]
    covered = sum(w * sign for w, (_, _, sign) in zip(weights, parts))
    if covered <= 0:
        return result
    shares = sum(item.shares * w * sign for w, (_, item, sign) in zip(weights, parts)) / covered
    return replace(result, shares=shares) if shares > 0 else result


def _comparable(current, prior):
    if prior is None:
        return "缺上年同季"
    if not current.shares or not prior.shares:
        return "本期或同期滚动股数不可核验"
    if current.profit is None or prior.profit is None:
        return "缺估值利润"
    if current.profit <= 0 or prior.profit <= 0:
        return "非正盈利"
    if abs(current.shares / prior.shares - 1) > 0.35:
        return "股数突变"
    if prior.margin is None:
        return "同期净利率不可核验"
    if prior.margin < 0.005:
        return "上年净利率低于 0.5%"
    return ""


def _growth(periods, reasons, notes, evidence):
    latest = max(periods)
    points = {i: _ttm(periods, i) for i in periods if i > latest - 24}
    rolling = []
    for i in range(latest - 19, latest + 1):
        current, prior = points.get(i), points.get(i - 4)
        if not current:
            continue
        excluded = _comparable(current, prior)
        growth = None if excluded else current.eps / prior.eps - 1
        sales = unit_sales = profit_growth = None
        if prior and (prior.revenue or 0) > 0 and current.revenue is not None:
            sales = current.revenue / prior.revenue - 1
            if current.shares and prior.shares and abs(current.shares / prior.shares - 1) <= 0.35:
                unit_sales = (1 + sales) * prior.shares / current.shares - 1
        if prior and (prior.profit or 0) > 0 and current.profit is not None:
            profit_growth = current.profit / prior.profit - 1
        rolling.append(replace(current, growth=growth, excluded=excluded, sales_growth=sales,
                               unit_sales_growth=unit_sales, profit_growth=profit_growth))
    samples = [p.growth for p in rolling if p.growth is not None]
    sales_samples = [p.sales_growth for p in rolling if p.sales_growth is not None]
    unit_samples = [p.unit_sales_growth for p in rolling if p.unit_sales_growth is not None]
    missing = f"近 20 季度可比 TTM 营收同比 {len(sales_samples)} 期、每股营收同比 {len(unit_samples)} 期"
    notes.append(missing)
    if not points[latest] or (points[latest].eps or 0) <= 0 or (points[latest].revenue or 0) <= 0:
        raise ValueError("最近报告期无法还原正的滚动 EPS")
    current = points[latest]
    outlook = starting_point(periods, current, evidence)
    intensities = []
    for i in range(0, -20, -4):
        annual, previous = periods.get(i), periods.get(i - 4)
        if (annual and previous and annual.revenue and annual.revenue > 0 and annual.equity and previous.equity
                and min(annual.equity, previous.equity) > 0):
            intensities.append((annual.equity + previous.equity) / 2 / annual.revenue)
    intensity = median(intensities) if len(intensities) >= 3 else None
    span = next((n for n in (5, 4, 3) if (p := points.get(latest - 4 * n))
                 and p.shares and (p.revenue or 0) > 0 and abs(current.shares / p.shares - 1) <= 0.35), None)
    margins_sample = [p.margin for p in rolling if (p.margin or 0) > 0 and p.revenue > 0]
    if not span or min(len(sales_samples), len(unit_samples)) < 8 or not intensity or len(margins_sample) < 3:
        reason = (missing + "，需至少 8 个及 3 至 5 年可比起点" if not span or min(len(sales_samples), len(unit_samples)) < 8
                  else "正净利率滚动样本不足 3 期" if len(margins_sample) < 3
                  else "近 5 年不足 3 组期初期末权益与营收，无法估算扩张用资")
        reasons.update(dict.fromkeys(SCENARIOS, reason))
        return tuple(rolling), outlook, {}, {}, intensity
    origin = points[latest - 4 * span]
    sales_cagr = (current.revenue / origin.revenue) ** (1 / span) - 1
    unit_cagr = ((current.revenue / current.shares) / (origin.revenue / origin.shares)) ** (1 / span) - 1
    sales_quantiles = list(map(float, np.percentile(sales_samples, [10, 25, 50])))
    unit_quantiles = list(map(float, np.percentile(unit_samples, [10, 25, 50])))
    p10, p25, p50 = map(min, zip(sales_quantiles, unit_quantiles))
    m10, m25, m50, m75 = map(float, np.percentile(margins_sample, [10, 25, 50, 75]))
    base = min(p50, sales_cagr, unit_cagr)
    conservative = min(p25, base, base / 2)
    demand = {"base": base, "conservative": conservative, "stress": min(p10, conservative, 0.0)}
    margins = {key: min(outlook.paths[key].margin, m) for key, m in (("base", m50), ("conservative", m25), ("stress", m10))}
    if m75 > max(outlook.paths["base"].margin, current.margin) + 1e-8:
        demand["repair"], margins["repair"] = base, m75
    else:
        reasons["repair"] = "不适用：滚动或起点净利率已达历史正净利率 P75，无额外修复依据"
    notes.append(f"{origin.end} 至 {current.end} · {span} 年营收 / 每股营收复合增速 {sales_cagr:.4%} / {unit_cagr:.4%}；"
                 f"当期净利率 {current.margin:.4%}，"
                 f"正净利率 P10 / P25 / P50 / P75：{m10:.2%} / {m25:.2%} / {m50:.2%} / {m75:.2%}。")
    notes.append("营收 / 每股营收同比 P10 / P25 / P50：" +
                 " / ".join(f"{a:.4%} / {b:.4%}" for a, b in zip(sales_quantiles, unit_quantiles)) +
                 "。只作需求代理，重叠季度并非独立样本。")
    if samples:
        eps_span = ((current.eps / origin.eps) ** (1 / span) - 1) if not _comparable(current, origin) else None
        quantiles = " / ".join(f"{p:.4%}" for p in np.percentile(samples, [10, 25, 50, 75]))
        notes.append(f"EPS 历史诊断：{len(samples)} 个重叠样本，P10 / P25 / P50 / P75 为 {quantiles}；"
                     + (f"{span} 年复合增速 {eps_span:.4%}；" if eps_span is not None else "")
                     + "不用于推导收入需求。")
    formulas = {
        "base": "需求参考 min(营收与每股营收同比 P50、两种营收复合增速)",
        "repair": "与基准同需求，净利率修复至 P75",
        "conservative": "需求取 min(基准需求，基准需求一半，营收与每股营收同比 P25)",
        "stress": "需求取 min(保守需求，营收与每股营收同比 P10，0%)，资本付款不低于 TTM",
    }
    for key, rate in list(demand.items()):
        reasons[key] = f"{formulas[key]} = {rate:.4%}；第 5 年净利率 {margins[key]:.4%}"
        if not -0.9 <= rate <= 1:
            del demand[key]
            reasons[key] += "；超出初筛范围"
    return tuple(rolling), outlook, demand, margins, intensity


def _payout(periods, values, reasons, notes):
    years = []
    for i in range(0, -20, -4):
        row = periods.get(i)
        if not row or row.paid is None or row.paid < 0 or row.recurring is None:
            break
        years.append(row)
    reasons["payout"] = f"仅 {len(years)} 个连续完整分红年度，至少需要 3 年"
    if len(years) >= 3:
        profit = sum(row.recurring for row in years)
        paid = sum(row.paid for row in years)
        reasons["payout"] = f"{len(years)} 年现金分红 {paid:,.2f} / 估值利润 {profit:,.2f}；计划比例，实付另受资金上限约束"
        if all(row.net is not None for row in years) and (net := sum(row.net for row in years)) > 0:
            notes.append(f"同期间法定归母口径派息率 {paid / net:.4%}（分母 {net:,.2f}），仅作对照。")
        if profit > 0 and paid <= profit:
            values["payout"] = paid / profit
        else:
            reasons["payout"] += "；累计利润非正或派息超过利润"
    return tuple(reversed(years))


def _cash_conversion(operating, consolidated, recurring):
    if operating is None or not (denominator := consolidated if consolidated is not None else recurring) or denominator <= 0:
        return None
    return min(1.0, operating / denominator)


def _working_capital_drivers(annual, ttm, revenue):
    def ratios(row, sales, recurring):
        denominator = row.consolidated_profit if row.consolidated_profit is not None else recurring
        if (not sales or sales <= 0 or not denominator or denominator <= 0
                or row.working_capital is None or row.adjusted_operating is None):
            return None
        return row.working_capital / sales, (row.adjusted_operating + row.working_capital) / denominator

    latest = ratios(ttm, revenue, ttm.profit)
    observed = [pair for p in annual if (pair := ratios(p, p.revenue, p.recurring)) is not None]
    if latest is None or len(observed) < 3:
        return None
    rates, before = zip(*observed)
    return WorkingCapital(latest[0], median(rates), latest[1], median(before))


def _cash_drivers(periods, coverage, values, reasons, notes):
    annual = [periods[i] for i in range(0, -20, -4) if i in periods]
    ratios = [ratio for p in annual if
              (ratio := _cash_conversion(p.adjusted_operating, p.consolidated_profit, p.recurring)) is not None]
    capital = [p.capex / p.revenue for p in annual if p.capex is not None and p.revenue and p.revenue > 0]
    conversion = median(ratios) if len(ratios) >= 2 else None
    capex = median(capital) if len(capital) >= 2 else None
    ttm = coverage[-1]
    limits = [(w.adjusted_operating - w.capex) / w.profit for w in coverage[:3]
              if w.adjusted_operating is not None and w.capex is not None and w.profit and w.profit > 0]
    limit = max(0.0, min(limits)) if limits else None
    current = _cash_conversion(ttm.adjusted_operating, ttm.consolidated_profit, ttm.profit)
    if ttm.cash is None or conversion is None or capex is None or current is None or limit is None or coverage[2].cash is None:
        notes.append("现金覆盖资料不全，分红能力待核验。人工覆盖仅作假设，缺失约束不按零填补。")
        if values.get("payout"):
            del values["payout"]
            reasons["payout"] += "；缺近期现金覆盖，需人工确认"
    for w in coverage:
        if w.cash is not None and (w.cash < 0 or w.ratio is not None and w.ratio < 1):
            notes.append(f"{w.window}经营现金减资本付款 {w.cash:,.2f}，"
                         + ("为负，需核验融资来源。" if w.cash < 0 else f"仅覆盖同期分红 {w.ratio:.2%}。"))
    notes.append("现金代理优先用合并现金 / 合并净利润，正向转化最高取 100%；缺合并利润时用估值利润比作受限代理。"
                 "可核对的金融现金净流入从经营现金中剔除；少数股东实际现金归属、金融分部及偿债仍需核验。")
    return conversion, capex, limit, current


def _pairs(periods, use_cash):
    records = []
    for i in range(-28, 1, 4):
        row, prior, before = (periods.get(i - lag) for lag in (0, 4, 8))
        if not row:
            continue
        increase = cash = equity = rate = None
        reason = "缺连续三年利润或期初权益"
        if (prior and before and row.recurring is not None and prior.recurring is not None
                and before.equity is not None):
            increase = row.recurring - prior.recurring
            cash = prior.net_investment
            equity = prior.equity - before.equity if prior.equity is not None else None
            invested = cash if use_cash else equity
            if invested is None:
                reason = "上年现金投入项不完整" if use_cash else "缺上年归母权益"
            elif before.equity <= 0 or invested <= before.equity * 0.01:
                reason = "上年净投入非正、过小或期初权益非正"
            elif prior.acquisitions and prior.acquisitions > before.equity * 0.1:
                reason = "并购支出超过期初权益 10%"
            elif row.shares and prior.shares and abs(row.shares / prior.shares - 1) > 0.35:
                reason = "股数突变"
            else:
                reason, rate = "", increase / invested
        before_borrowing = cash + prior.borrowing if cash is not None else None
        records.append(Investment(row.end, increase, cash, equity, rate, reason, before_borrowing))
    return tuple(records)


def _investments(periods, reasons, notes):
    # Keep one denominator throughout the series. Do not switch to improve a poor return.
    records = _pairs(periods, True)
    basis = "上年现金净投入"
    if sum(i.cash is not None for i in records) < 3:
        records = _pairs(periods, False)
        basis = "上年归母权益净增额（代理）"
        notes.append("现金净投入完整期不足 3 年，历史观察使用权益变动代理，需核验增发、回购及其他综合收益。")
    rates = [i.rate for i in records if i.rate is not None]
    observed = f"{median(rates):.4%}" if rates else "不可用"
    reasons["new_return"] = (f"稳定期假设无超额回报，R = 最终 k；本年利润增量 / {basis} 的历史中位数 "
                             f"{observed}（{len(rates)}/{len(records)}），不外推")
    return records


def estimate(periods, annual_end, session, horizon, risk=None, *, evidence=None, dividend_growth_cap=0.01):
    """Align fiscal quarters to the known FY end, including 52/53-week years."""
    source = periods if isinstance(periods, FinancialHistory) else FinancialHistory(tuple(periods))
    aligned = {}
    for row in source.periods:
        if row.end > session or (row.announced and not row.end <= row.announced <= session):
            continue
        days = (row.end - annual_end).days
        index = round(days / 91.3125)
        if abs(index * 91.3125 - days) > 22 or row.quarter != (index - 1) % 4 + 1 or index > 3:
            continue
        if index not in aligned or (row.announced or row.end) > (aligned[index].announced or aligned[index].end):
            aligned[index] = row
    if 0 not in aligned:
        raise ValueError("缺少与起点年报一致的历史财报")
    values, reasons, notes = {}, {}, list(source.notes)
    blockers, warnings, gap = financial_checks(aligned)
    if blockers:
        notes.insert(0, "财务口径待核验：以下 TTM、分位数、盈利起点、预测和价格均为隔离试算，不纳入有效筛选。")
        notes.extend(blockers)
    rolling, outlook, demand, margins, intensity = _growth(aligned, reasons, notes, evidence)
    years = _payout(aligned, values, reasons, notes)
    coverage = coverage_windows(aligned)
    conversion, capex, limit, current_conversion = _cash_drivers(aligned, coverage, values, reasons, notes)
    current, ttm = rolling[-1], coverage[-1]
    working = _working_capital_drivers([aligned[i] for i in range(0, -20, -4) if i in aligned], ttm, current.revenue)
    drivers = Drivers(outlook, demand, margins, intensity, conversion, capex, current_conversion,
                      ttm.capex / current.revenue if ttm.capex is not None else None, limit, aligned[0].dps, working, dividend_growth_cap)
    investments = _investments(aligned, reasons, notes)
    reasons["cost"] = "缺少同期国债、风险溢价或至少 104 个配对周收益"
    result = Estimate(tuple(aligned[i] for i in sorted(aligned)), rolling, years, investments,
                      values, reasons, tuple(notes), drivers, coverage, horizon,
                      blockers=blockers, quality_notes=(*warnings, *structure_alerts(outlook)), critical_share_gap=gap,
                      market_pe=tuple((d, p) for d, p in source.market_pe if d <= session), history_notes=source.notes)
    rates, _ = result.resolve({})
    result = replace(result, values=rates)
    return result.with_risk(risk, session) if risk else result
