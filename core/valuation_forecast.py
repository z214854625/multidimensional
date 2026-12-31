"""Conditional operating paths for screening, separate from the audited project budget."""

from dataclasses import dataclass
from statistics import median

from core.stock_valuation import PERPETUAL_GROWTH as G, SCENARIOS, Terminal, finite, present_value


@dataclass(frozen=True)
class Start:
    year: int
    revenue: float
    profit: float
    shares: float
    basis: str

    @property
    def eps(self):
        return self.profit / self.shares

    @property
    def margin(self):
        return self.profit / self.revenue


@dataclass(frozen=True)
class FiscalEvidence:
    revenue: float
    profit: float
    source: str

    def __post_init__(self):
        finite(self.revenue, "未披露期间收入", minimum=0, strict=True)
        finite(self.profit, "未披露期间估值利润")
        if not self.source.strip():
            raise ValueError("请填写经营预测的依据")


@dataclass(frozen=True)
class FiscalOutlook:
    ttm: Start
    normal: Start | None
    forecasts: tuple[Start, ...]
    paths: dict[str, Start]
    alternate: Start
    # Prior FY, remaining sales, remaining profit, remaining sales / cumulative sales.
    seasons: tuple = ()
    flat_profit: float | None = None
    partial: bool = False
    flags: tuple[str, ...] = ()
    evidence: FiscalEvidence | None = None


def starting_point(periods, ttm, evidence=None):
    latest = max(periods)
    row = periods[latest]
    year = periods[0].end.year + int(latest != 0)
    actual = Start(year, ttm.revenue, ttm.profit, ttm.shares, "已实现 TTM")
    margins = [p.recurring / p.revenue for i in range(0, -20, -4)
               if (p := periods.get(i)) and p.revenue and p.revenue > 0 and p.recurring is not None]
    normal = (Start(year, ttm.revenue, ttm.revenue * min(ttm.margin, median(margins)), ttm.shares,
                    "正常化代理：TTM 收入 × min(TTM 利润率，近五年财年利润率中位数)")
              if len(margins) >= 3 and median(margins) > 0 else None)
    if latest == 0:
        annual = Start(year, ttm.revenue, ttm.profit, ttm.shares, "完整财年")
        return FiscalOutlook(actual, normal, (), dict.fromkeys(SCENARIOS, annual), annual)
    seasons = []
    for i in (0, -4, -8):
        annual, prior = periods.get(i), periods.get(i - 4 + latest)
        if not annual or not prior or not prior.revenue or prior.revenue <= 0:
            continue
        if None in (annual.revenue, annual.recurring, prior.recurring) or annual.revenue <= prior.revenue:
            continue
        sales = annual.revenue - prior.revenue
        seasons.append((annual.end, sales, annual.recurring - prior.recurring, sales / prior.revenue))
    forecasts, flags = [], []

    def completion(name, revenue, profit):
        return Start(year, row.revenue + revenue, row.recurring + profit, row.shares, name)

    seasonal = None
    if len(seasons) >= 2 and row.revenue > 0:
        remaining = row.revenue * median(s[3] for s in seasons)
        margin = min(row.recurring / row.revenue, median(s[2] / s[1] for s in seasons))
        seasonal = completion("历史季节性 · 对照", remaining, remaining * margin)
        forecasts.append(seasonal)
    prior = periods.get(latest - 4)
    flat = yoy = downside = None
    if seasons and seasons[0][0] == periods[0].end:
        _, prior_sales, prior_profit, _ = seasons[0]
        flat = completion("上年剩余期间同比持平", prior_sales, prior_profit)
        forecasts.append(flat)
        if prior.recurring > 0 and row.revenue > 0:
            sales_yoy, profit_yoy = row.revenue / prior.revenue - 1, row.recurring / prior.recurring - 1
            # Continuing a positive growth rate must not magnify the loss in a negative comparison quarter.
            if prior_profit > 0:
                yoy = completion("延续本年累计同比", prior_sales * (1 + sales_yoy), prior_profit * (1 + profit_yoy))
                forecasts.append(yoy)
            previous, prior_previous = periods.get(latest - 1), periods.get(latest - 5)
            recent_sales, recent_profit = [sales_yoy, 0], [profit_yoy, 0]
            if latest > 1 and previous and prior_previous:
                for field, series in (("revenue", recent_sales), ("recurring", recent_profit)):
                    a, b = getattr(previous, field), getattr(prior_previous, field)
                    if a is not None and b is not None and (earlier := getattr(prior, field) - b) > 0:
                        series.append((getattr(row, field) - a) / earlier - 1)
            downside = completion("延续较弱的累计 / 最近单季同比",
                                  prior_sales * (1 + max(-1, min(recent_sales))),
                                  prior_profit + abs(prior_profit) * min(recent_profit))
            forecasts.append(downside)
        if prior_profit > 0 and any((p.profit - row.recurring) / prior_profit - 1 > 1 for p in forecasts):
            flags.append("补全对照的剩余利润同比超过 100%")
        elif prior_profit <= 0:
            flags.append("上年剩余期间利润非正，利润同比不适用")
    informed = None
    if evidence:
        informed = completion(f"人工经营预测 · {evidence.source.strip()}", evidence.revenue, evidence.profit)
        forecasts.append(informed)
        if flat and prior_profit > 0 and evidence.profit / prior_profit - 1 > 1:
            flags.append("人工补全的剩余利润同比超过 100%")

    previous = periods.get(latest - 1)
    prior_profit = 0.0 if latest == 1 else previous.recurring if previous else None
    run_rate = None if prior_profit is None else row.recurring + (4 - latest) * (row.recurring - prior_profit)
    base = informed or yoy or flat or actual
    if base is actual:
        flags.append("缺可比剩余期间，沿用已实现 TTM")
    conservative = min((p for p in (base, flat) if p is not None), key=lambda p: p.eps)
    stress = min((p for p in (conservative, downside) if p is not None), key=lambda p: p.eps)
    if min(base.profit, conservative.profit, stress.profit) <= 0:
        raise ValueError("有情景的补全财年盈利非正，不适用正盈利初筛")
    if base.eps / actual.eps - 1 > 0.20:
        flags.append("基准补全 EPS 高于已实现 TTM 超过 20%")
    # Keep a separately priced check on the assumption of no additional earnings recovery.
    alternate = min((p for p in (base, flat, actual, normal) if p is not None and p.profit > 0),
                    key=lambda p: p.eps)
    return FiscalOutlook(actual, normal, tuple(forecasts),
                         {"base": base, "repair": base, "conservative": conservative, "stress": stress},
                         alternate, tuple(seasons), run_rate, True, tuple(flags), evidence)


@dataclass(frozen=True)
class Coverage:
    window: str
    operating: float | None
    capex: float | None
    borrowing: float | None
    paid: float | None
    profit: float | None
    consolidated_profit: float | None = None
    minority_profit: float | None = None
    financial_net: float | None = None
    adjusted_operating: float | None = None
    working_capital: float | None = None

    @property
    def cash(self):
        if None not in (self.operating, self.capex):
            return self.operating - self.capex
        return None

    @property
    def ratio(self):
        return self.cash / self.paid if self.cash is not None and self.paid and self.paid > 0 else None


def coverage_windows(periods):
    def combine(label, parts, annual=False):
        def total(field):
            if any(not row or getattr(row, field) is None for row, _ in parts):
                return None
            return sum(sign * getattr(row, field) for row, sign in parts)
        operating, financial = total("operating"), total("financial_net")
        adjusted = operating - max(0, financial) if operating is not None and financial is not None else operating
        return Coverage(label, operating, total("capex"), total("borrowing"),
                        total("paid") if annual else None, total("recurring"), total("consolidated_profit"),
                        total("minority_profit"), financial, adjusted, total("working_capital"))

    windows = [combine(f"近 {n} 年", [(periods.get(-4 * i), 1) for i in range(n)], True)
               for n in (5, 3, 2)]
    latest = max(periods)
    parts = [(periods[latest], 1)]
    if latest > 0:
        windows.append(combine("最新累计", parts))
        parts += [(periods[0], 1), (periods.get(latest - 4), -1)]
    return (*windows, combine("TTM", parts))


@dataclass(frozen=True)
class OperatingYear:
    # All amounts are per share in reporting currency until the common FX conversion.
    sales: float
    margin: float
    eps: float
    growth: float
    investment: float | None
    operating: float | None
    capex: float | None
    planned: float
    available: float | None
    shortfall: float | None
    dividend: float
    retained: float
    unused_retained: float | None
    working_capital: float | None


@dataclass(frozen=True)
class WorkingCapital:
    current_rate: float
    normal_rate: float
    current_before_conversion: float
    normal_before_conversion: float


@dataclass(frozen=True)
class Drivers:
    outlook: FiscalOutlook
    demand: dict[str, float]
    margins: dict[str, float]
    intensity: float | None
    normal_conversion: float | None
    normal_capex: float | None
    current_conversion: float | None
    current_capex: float | None
    cash_limit: float | None
    last_dps: float | None
    working: WorkingCapital | None = None
    dividend_growth_cap: float | None = 0.01

    @property
    def start(self):
        return self.outlook.paths["base"]

    def project(self, horizon, payout, overrides, *, starts=None, scenarios=SCENARIOS, joint=None, conservative_end=None):
        plans = {}
        for key in scenarios:
            if key not in overrides and key not in self.demand:
                continue
            start = (starts or self.outlook.paths)[key]
            sales, margin, eps = start.revenue / start.shares, start.margin, start.eps
            rows = []
            shortfall = 0.0
            opening_limits = [eps * payout]
            if self.dividend_growth_cap is not None and self.last_dps is not None:
                opening_limits.append(self.last_dps)
            if self.cash_limit is not None:
                opening_limits.append(eps * self.cash_limit)
            retained = eps - min(opening_limits)
            for year in range(1, horizon + 1):
                # Calendar fade is independent of the user's chosen sale date.
                t = min(1.0, (year - 1) / 5)
                if joint is not None:
                    ordinary = joint[year - 1]
                    previous = start.revenue / start.shares if year == 1 else joint[year - 2].sales
                    next_sales = sales * (1 + max(-0.95, ordinary.sales / previous - 1 - 0.05))
                    margin = ordinary.margin * (1 - 0.20 * min(year / 5, 1))
                    next_eps = next_sales * margin
                elif key in overrides:
                    next_eps = eps * (1 + overrides[key])
                    next_sales = next_eps / margin
                else:
                    demand = self.demand[key]
                    capacity = retained / sales / self.intensity
                    rate = min(demand * (1 - t) + G * t, capacity)
                    next_sales = sales * (1 + rate)
                    goal = self.margins[key] if key == "repair" else min(self.margins[key], start.margin)
                    fade = 5
                    if key == "conservative" and conservative_end is not None:
                        # Set the actual exit margin even for a holding period shorter than five years.
                        goal, fade = conservative_end, min(5, horizon)
                    margin = start.margin + (goal - start.margin) * min(year / fade, 1)
                    next_eps = next_sales * margin
                investment = max(0, next_sales - sales) * self.intensity if self.intensity else None
                planned = next_eps * payout
                limits = [planned]
                if joint is not None:
                    limits.append(ordinary.dividend * 0.5)
                if self.dividend_growth_cap is not None and self.last_dps is not None:
                    limits.append(self.last_dps * (1 + self.dividend_growth_cap) ** year)
                if self.cash_limit is not None:
                    limits.append(next_eps * self.cash_limit)
                operating = capex = available = working = None
                if None not in (self.current_capex, self.normal_capex):
                    intensity = self.current_capex * (1 - t) + self.normal_capex * t
                    capex = next_sales * intensity
                    if key == "stress":
                        capex = max(capex, self.current_capex * self.outlook.ttm.revenue / self.outlook.ttm.shares)
                    if joint is not None and ordinary.capex is not None:
                        capex = max(capex, ordinary.capex)
                if self.working:
                    w = self.working
                    conversion = w.current_before_conversion * (1 - t) + w.normal_before_conversion * t
                    working = next_sales * max(0, w.current_rate * (1 - t) + w.normal_rate * t)
                    if joint is not None:
                        working *= 1.2
                    operating = min(next_eps, next_eps * conversion - working)
                elif None not in (self.current_conversion, self.normal_conversion):
                    conversion = self.current_conversion * (1 - t) + self.normal_conversion * t
                    if joint is not None:
                        conversion -= 0.20 * abs(conversion)
                    operating = next_eps * conversion
                if capex is not None and operating is not None:
                    available = operating - capex
                if investment is not None:
                    limits.append(next_eps - investment)
                if available is not None:
                    funds = min(available, next_eps - investment) if investment is not None else available
                    limits.append(funds - shortfall)
                    shortfall = max(0.0, shortfall - funds)
                dividend = max(0.0, min(limits))
                retained = next_eps - dividend
                rows.append(OperatingYear(next_sales, margin, next_eps, next_eps / eps - 1, investment,
                                          operating, capex, planned, available,
                                          shortfall if available is not None else None, dividend, retained,
                                          retained - investment if investment is not None else None, working))
                eps, sales = next_eps, next_sales
            plans[key] = tuple(rows)
        return plans


def _transition(last, growth, stable_use):
    """Fade the exit year's funding intensity over two post-sale years."""
    ratio = last.investment / last.eps if last.investment is not None else 1 - last.dividend / last.eps
    if last.available is not None:
        ratio = max(ratio, 1 - last.available / last.eps)
    ratio = min(1, max(0, ratio))
    for i in (1, 2):
        b = ratio + (stable_use - ratio) * i / 3
        eps = last.eps * (1 + growth) ** i
        yield eps, b, eps * (1 - b)


def transition_budget(last, stable_return):
    return _transition(last, G, G / stable_return)


def zero_growth_transition(last, conversion):
    # The unconverted fraction is a cash cost assumption, not growth reinvestment.
    return _transition(last, 0.0, 1 - conversion)


def projected_terminal(last_eps, cost, stable_return, plan=None):
    if plan is None:
        return Terminal(last_eps * (1 + G), cost, stable_return)
    scale = last_eps / plan[-1].eps
    flows = tuple(flow * scale for _, _, flow in transition_budget(plan[-1], stable_return))
    return Terminal(last_eps * (1 + G) ** (1 + len(flows)), cost, stable_return, flows)


def linked_return_for_sale(last_eps, sale, cost, plan):
    # The post-sale forecast is affine in the stable reinvestment rate, including both transition years.
    last = plan[-1]
    scale = last_eps / last.eps

    def value(use):
        flows = tuple(flow * scale for _, _, flow in _transition(last, G, use))
        stable = last_eps * (1 + G) ** (len(flows) + 1) * (1 - use) / (cost - G)
        return present_value(flows, cost) + stable / (1 + cost) ** len(flows)

    lower, upper = value(1.0), value(0.0)
    if sale <= lower:
        return None, "过渡现金已覆盖，无需正的稳定期分配；R 仍须大于 g"
    if sale >= upper:
        return None, "即使稳定再投资趋近零，有限 R 也不能达到要求"
    new_return = G * (upper - lower) / (upper - sale)
    return new_return, "过渡与终值同步重算" + ("；高于自动筛选上限 100%" if new_return > 1 else "")
