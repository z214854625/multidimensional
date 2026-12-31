"""Year-end cash-flow valuation. All prices and returns are conditional on the inputs."""

from dataclasses import asdict, dataclass, replace
from datetime import date
from math import exp, isclose, isfinite, log
from typing import Mapping


PERPETUAL_GROWTH = 0.01
SCENARIOS = ("base", "repair", "conservative", "stress")


def finite(value, label, *, minimum=None, strict=False, maximum=None):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{label}：须填写有效数值") from None
    if not isfinite(number):
        raise ValueError(f"{label}：须填写有效数值")
    if minimum is not None and (number < minimum or (strict and number == minimum)):
        raise ValueError(f"{label}：须{'大于' if strict else '不低于'} {minimum:g}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{label}：须不高于 {maximum:g}")
    return number


def per_share(amount, shares, fx):
    """Amounts and shares use the same scale; FX is reporting currency per quote currency."""
    return finite(amount, "财报币金额") / finite(shares, "对应股数", minimum=0, strict=True) / finite(
        fx, "财报币 / 报价币汇率", minimum=0, strict=True,
    )


def depreciation_before_profit_ratio(profit, depreciation, tax, revenue, separate_after_tax=0):
    return (profit - separate_after_tax + depreciation * (1 - tax)) / finite(revenue, "起点收入", minimum=0, strict=True)


def profit_after_depreciation(revenue, ratio, pretax_savings, depreciation, tax, other_after_tax=0, separate_after_tax=0):
    return revenue * ratio + (pretax_savings - depreciation) * (1 - tax) + separate_after_tax + other_after_tax


def present_value(receipts, rate):
    factor = 1 + finite(rate, "折现率", minimum=-1, strict=True)
    return sum(amount / factor**year for year, amount in enumerate(receipts, 1))


@dataclass(frozen=True)
class Path:
    eps: tuple[float, ...]
    dividends: tuple[float, ...]
    sale: float

    def __post_init__(self):
        if not self.eps or len(self.eps) != len(self.dividends):
            raise ValueError("EPS 与股息的预测年数必须一致且至少一年")
        for value in self.eps:
            finite(value, "EPS")
        for value in (*self.dividends, self.sale):
            finite(value, "股息或除息卖价", minimum=0)

    @property
    def years(self):
        return len(self.eps)

    @property
    def exit_pe(self):
        return self.sale / self.eps[-1] if self.eps[-1] > 0 else None

    def value(self, rate):
        return present_value(self.dividends[:-1] + (self.dividends[-1] + self.sale,), rate)

    def returns(self, price):
        price = finite(price, "测试买价", minimum=0, strict=True)
        wealth = (sum(self.dividends) + self.sale) / price
        if wealth == 0:
            return {"irr": None, "total": -1.0, "wealth_annualized": -1.0}
        # All receipts are nonnegative, so the discount-factor equation is monotonic.
        # Solve in the discount factor to support both negative and large positive IRRs.
        flows = self.dividends[:-1] + (self.dividends[-1] + self.sale,)
        low, high = 0.0, exp(min(
            (log(price) - log(amount)) / year
            for year, amount in enumerate(flows, 1) if amount > 0
        ))
        for _ in range(100):
            mid = (low + high) / 2
            if sum(amount * mid**year for year, amount in enumerate(flows, 1) if amount) < price:
                low = mid
            else:
                high = mid
        return {"irr": 2 / (low + high) - 1, "total": wealth - 1, "wealth_annualized": wealth ** (1 / self.years) - 1}


def fixed_multiple(eps, dividends, multiple):
    eps = tuple(finite(value, "EPS") for value in eps)
    if not eps or eps[-1] <= 0:
        raise ValueError("固定 PE 估值要求退出年度 EPS 为正")
    return Path(eps, tuple(dividends), eps[-1] * finite(multiple, "退出 PE", minimum=0, strict=True))


@dataclass(frozen=True)
class Terminal:
    earnings: float
    cost: float
    return_on_new_equity: float
    transition: tuple[float, ...] = ()

    def __post_init__(self):
        finite(self.earnings, "首个稳定年可持续盈利", minimum=0, strict=True)
        finite(self.cost, "股权资本成本 k", minimum=PERPETUAL_GROWTH, strict=True)
        finite(self.return_on_new_equity, "新增股权投资回报率 R", minimum=PERPETUAL_GROWTH, strict=True)
        for value in self.transition:
            finite(value, "退出后过渡期 FCFE")

    @property
    def reinvestment_rate(self):
        return PERPETUAL_GROWTH / self.return_on_new_equity

    @property
    def first_fcfe(self):
        return self.earnings * (1 - self.reinvestment_rate)

    @property
    def transition_pv(self):
        return present_value(self.transition, self.cost)

    @property
    def value(self):
        spread_ratio = ((self.return_on_new_equity - PERPETUAL_GROWTH) / (self.cost - PERPETUAL_GROWTH))
        stable = self.earnings * spread_ratio / self.return_on_new_equity
        return self.transition_pv + stable / (1 + self.cost) ** len(self.transition)


@dataclass(frozen=True)
class EarningsAdjustments:
    recurring_cost: float
    incentive_adjustment: float
    investment_income: float
    investment_dividends: float
    other_adjustment: float
    offset_cost: float = 0

    def apply(self, profit):
        return (
            finite(profit, "归母利润 N") - finite(self.recurring_cost, "补扣持续成本", minimum=0)
            + finite(self.incentive_adjustment, "激励调整") - finite(self.offset_cost, "估算抵消稀释成本", minimum=0)
            - finite(self.investment_income, "剥离投资净收益")
            + finite(self.investment_dividends, "保留的实收投资股息", minimum=0)
            + finite(self.other_adjustment, "其他盈利调整")
        )


@dataclass(frozen=True)
class BudgetYear:
    earnings: float
    depreciation: float
    capex: float
    working_capital: float
    borrowing: float
    other_cash: float
    tax_adjustment: float = 0

    def __post_init__(self):
        finite(self.earnings, "校正后盈利 E")
        finite(self.depreciation, "折旧摊销", minimum=0)
        finite(self.capex, "资本付款", minimum=0)
        finite(self.working_capital, "营运资金增量")
        finite(self.borrowing, "净借款")
        finite(self.other_cash, "其他现金调整")
        finite(self.tax_adjustment, "账面所得税与现金税差额")

    @property
    def fcfe(self):
        return (self.earnings + self.depreciation - self.capex - self.working_capital
                + self.borrowing + self.other_cash + self.tax_adjustment)

    @property
    def investment_rate(self):
        return (self.earnings - self.fcfe) / self.earnings if self.earnings > 0 else None


@dataclass(frozen=True)
class CashYear:
    profit: float
    earnings: float | None
    depreciation: float
    capex: float
    working_capital: float
    borrowing: float
    other_cash: float
    diluted_shares: float
    dividend_shares: float
    fx: float
    planned_dividends: float
    funding_sources: float
    funding_uses: float
    adjustments: EarningsAdjustments | None = None
    diluted_adjustment: float = 0
    tax_adjustment: float = 0
    new_borrowing: float | None = None
    actual_adjustment: float = 0
    reserve_increase: float = 0
    priority_uses: float = 0
    restricted_funds: float = 0
    buybacks: float = 0
    offset_buybacks: float = 0
    valuation_adjustment: float = 0
    dividend_tax: float = 0
    dividend_fx: float | None = None
    quoted_dividend: float | None = None
    book_tax: float | None = None
    cash_tax: float | None = None

    def budget(self):
        if self.adjustments is None:
            earnings = finite(self.earnings, "校正后盈利 E")
        else:
            if self.earnings is not None:
                raise ValueError("已逐项调整 N，不可重复输入 E")
            earnings = self.adjustments.apply(self.profit)
        tax = self.tax_adjustment
        if self.book_tax is not None or self.cash_tax is not None:
            if tax:
                raise ValueError("已分列所得税和现金税，不可重复调整税差")
            tax = finite(self.book_tax, "已计所得税") - finite(self.cash_tax, "现金税")
        return BudgetYear(earnings, self.depreciation, self.capex, self.working_capital,
                          self.borrowing, self.other_cash, tax)


@dataclass(frozen=True)
class CashValuation:
    path: Path
    terminal: Terminal
    ledger: tuple[dict, ...]
    net_equity: float
    exit_shares: float
    exit_fx: float
    fixed_ownership: bool
    realization: float
    independent_assets: float
    budgets: tuple[BudgetYear, ...]

    def compare_fcfe(self, shares_today, fx_today, independent_assets_today):
        shares_today = finite(shares_today, "估值日股数", minimum=0, strict=True)
        if not self.fixed_ownership or not isclose(shares_today, self.exit_shares):
            raise ValueError("持有期股数或资金权利可能变化，未经归属调整不做 FCFE 独立现值")
        # Discount both paths in reporting currency at k, then translate once at x0.
        k = self.terminal.cost
        factor = (1 + k) ** self.path.years
        flows = present_value((row["fcfe"] for row in self.ledger), k)
        receipts = present_value((row["dividend"] * row["dividend_fx"] * row["dividend_shares"]
                                  for row in self.ledger), k)
        today = finite(independent_assets_today, "估值日独立净权益")
        terminal = self.terminal.value / factor
        exit_equity = self.net_equity / factor
        b = receipts + terminal + exit_equity
        c = flows + terminal + today
        return {key: per_share(value, shares_today, fx_today) for key, value in {
            "b": b, "c": c, "difference": c - b, "fcfe": flows, "receipts": receipts,
            "terminal": terminal, "exit_equity": exit_equity, "assets_today": today,
        }.items()}

    def fcfe_check(self, shares_today, fx_today, independent_assets_today):
        return self.compare_fcfe(shares_today, fx_today, independent_assets_today)["c"]


def _cash_year(year, number, opening, cumulative_adjustment, allow_borrowed_dividends):
    budget = year.budget()
    fcfe = budget.fcfe
    numerator = finite(year.profit, "利润 N") + finite(year.diluted_adjustment, "摊薄分子调整")
    eps = per_share(numerator, year.diluted_shares, year.fx)
    if year.new_borrowing is None and year.borrowing:
        raise ValueError("须分列新增借款与偿还本金，不能用净借款代替禁派金额")
    gross = finite(year.new_borrowing if year.new_borrowing is not None else 0, "新增借款", minimum=0)
    repayment = finite(gross - year.borrowing, "偿还本金", minimum=0)
    sources = finite(year.funding_sources, "发行等其他资金来源", minimum=0)
    uses = finite(year.funding_uses, "其他实际资金用途", minimum=0)
    buybacks = finite(year.buybacks, "实际回购付款", minimum=0)
    offset_buybacks = finite(year.offset_buybacks, "其中抵消稀释回购", minimum=0, maximum=buybacks)
    offset_cost = year.adjustments.offset_cost if year.adjustments else 0

    # Economic dilution costs are not cash uses. Only actual payments settle the cash ledger.
    actual_fcfe = fcfe + offset_cost + finite(year.actual_adjustment, "其他实收实付还原")
    available = opening + actual_fcfe + sources - finite(year.reserve_increase, "最低运营现金增量")
    commitments = finite(year.priority_uses, "优先承诺用途", minimum=0)
    prohibited = finite(year.restricted_funds, "其他禁派资金", minimum=0)
    if not allow_borrowed_dividends:
        prohibited += gross
    limit = max(0.0, available - commitments - prohibited)
    planned = max(0.0, finite(year.planned_dividends, "计划现金股息"))
    paid = min(planned, limit)
    actual_balance = available - paid - buybacks - uses
    if actual_balance < -1e-9:
        raise ValueError(f"资金缺口 {-actual_balance:,.4f}：核对优先承诺、实际付款及融资计划后重算")
    actual_balance = max(0.0, actual_balance)
    cumulative_adjustment += offset_buybacks - offset_cost + finite(year.valuation_adjustment, "其他估值余额调节")
    balance = actual_balance + cumulative_adjustment

    dividend_fx = finite(year.dividend_fx if year.dividend_fx is not None else year.fx,
                         "股息收款日汇率", minimum=0, strict=True)
    gross_dividend = per_share(paid, year.dividend_shares, dividend_fx)
    if year.quoted_dividend is not None:
        quoted = finite(year.quoted_dividend, "报价币每股计划股息", minimum=0)
        if quoted and not planned:
            raise ValueError("有报价币股息时须填写公司计划现金股息")
        gross_dividend = quoted * paid / planned if planned else 0.0
    tax = finite(year.dividend_tax, "个人股息税费率", minimum=0, maximum=1)
    return {
        "year": number, "profit": year.profit, "diluted_adjustment": year.diluted_adjustment,
        "numerator": numerator, "diluted_shares": year.diluted_shares, "fx": year.fx, "eps": eps,
        **(asdict(year.adjustments) if year.adjustments else {}), **asdict(budget),
        "book_tax": year.book_tax, "cash_tax": year.cash_tax,
        "new_borrowing": gross, "repayment": repayment, "fcfe": fcfe,
        "actual_adjustment": year.actual_adjustment, "actual_fcfe": actual_fcfe,
        "opening_balance": opening, "sources": sources, "reserve_increase": year.reserve_increase,
        "available": available, "priority_uses": commitments, "prohibited": prohibited, "limit": limit,
        "planned": planned, "paid": paid, "buybacks": buybacks, "offset_buybacks": offset_buybacks,
        "uses": uses, "actual_balance": actual_balance, "valuation_adjustment": year.valuation_adjustment,
        "cumulative_adjustment": cumulative_adjustment, "balance": balance,
        "dividend_shares": year.dividend_shares, "dividend_fx": dividend_fx, "quoted_dividend": year.quoted_dividend,
        "gross_dividend": gross_dividend, "dividend_tax": tax, "dividend": gross_dividend * (1 - tax),
    }


def linked_cash_flow(years, terminal, *, opening_balance, realization, independent_assets, exit_shares, exit_fx,
                     opening_adjustment=0, allow_borrowed_dividends=False, budgets=()):
    actual_balance = finite(opening_balance, "期初可用余额", minimum=0)
    adjustment = finite(opening_adjustment, "期初估值余额调节")
    realization = finite(realization, "余额实现比例", minimum=0, maximum=1)
    independent_assets = finite(independent_assets, "退出时其他独立净权益")
    exit_shares = finite(exit_shares, "退出对应股数", minimum=0, strict=True)
    exit_fx = finite(exit_fx, "退出汇率", minimum=0, strict=True)
    budgets = tuple(budgets)
    if budgets and (len(budgets) != len(terminal.transition) + 2
                    or tuple(row.fcfe for row in budgets[:-2]) != terminal.transition
                    or budgets[-2].earnings != terminal.earnings):
        raise ValueError("过渡现金流和首个稳定年盈利须取自同一份退出后预算")
    ledger = []
    fixed_ownership = True
    for number, year in enumerate(years, 1):
        try:
            row = _cash_year(year, number, actual_balance, adjustment, allow_borrowed_dividends)
        except ValueError as exc:
            raise ValueError(f"第 {number} 年{exc}") from exc
        ledger.append(row)
        actual_balance, adjustment = row["actual_balance"], row["cumulative_adjustment"]
        fixed_ownership &= (
            not year.funding_sources and not year.funding_uses and year.buybacks == year.offset_buybacks
            and isclose(year.diluted_shares, exit_shares)
            and isclose(year.dividend_shares, exit_shares)
        )
    net_equity = realization * (actual_balance + adjustment) + independent_assets
    sale = per_share(terminal.value + net_equity, exit_shares, exit_fx)
    path = Path(tuple(row["eps"] for row in ledger), tuple(row["dividend"] for row in ledger), sale)
    return CashValuation(path, terminal, tuple(ledger), net_equity, exit_shares, exit_fx, fixed_ownership,
                         realization, independent_assets, budgets)


def holding_period_repair(base, repair):
    """Preserve the repair holder's receipts, capital structure and exit assets, but not its future operations."""
    if base.path.years != repair.path.years:
        raise ValueError("修复与基准的卖出年必须一致")
    sale = per_share(base.terminal.value + repair.net_equity, repair.exit_shares, repair.exit_fx)
    return replace(repair.path, sale=sale)


@dataclass(frozen=True)
class ScenarioWeights:
    values: Mapping[str, float]
    source: str
    as_of: str
    alternate: Mapping[str, float] | None = None

    def compare(self, prices):
        if not self.source.strip() or not self.as_of.strip():
            raise ValueError("综合价须填写权重依据及日期")
        try:
            date.fromisoformat(self.as_of)
        except ValueError:
            raise ValueError("权重依据日期无效") from None
        if self.alternate is None or self.values == self.alternate:
            raise ValueError("综合价须提供一组不同的替代权重进行测试")
        results = []
        for label, weights in (("原权重", self.values), ("替代权重", self.alternate)):
            if set(weights) != set(SCENARIOS):
                raise ValueError(f"{label}须包括四条情景")
            validated = {key: finite(value, label, minimum=0, maximum=1) for key, value in weights.items()}
            if not isclose(sum(validated.values()), 1.0, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"{label}之和必须为 100%")
            results.append(sum(validated[key] * prices[key] for key in SCENARIOS))
        return tuple(results)


def five_prices(paths, target, floor=None, weights=None):
    if "base" not in paths or len({path.years for path in paths.values()}) != 1:
        raise ValueError("须有基准路径，且各情景的预测年数必须一致")
    target = finite(target, "目标年化收益", minimum=-1, strict=True)
    prices = {key: paths[key].value(target) if key in paths else None for key in SCENARIOS}
    conservative = None
    if floor is not None:
        floor = finite(floor, "保守底线", minimum=-1, strict=True)
        if "conservative" in paths:
            conservative = paths["conservative"].value(floor)
    combined = None
    if weights is not None:
        if set(paths) != set(SCENARIOS):
            raise ValueError("综合价须有完整的四条情景及各自权重")
        combined, _ = weights.compare(prices)
    return {
        "base": prices["base"], "repair": prices["repair"],
        "dual": min(prices["base"], conservative) if conservative is not None else None,
        "stress": prices["stress"], "combined": combined,
    }


def required_exit(dividends, price, target, exit_eps=None):
    price = finite(price, "测试买价", minimum=0, strict=True)
    dividends = tuple(finite(value, "每股实收股息", minimum=0) for value in dividends)
    if not dividends:
        raise ValueError("至少需要一年的股息路径")
    target = finite(target, "目标年化", minimum=-1, strict=True)
    price_without_dividends = price - present_value(dividends, target)
    sale_equation = price_without_dividends * (1 + target) ** len(dividends)
    required_sale = max(0.0, sale_equation)
    required_pe = required_sale / exit_eps if exit_eps is not None and exit_eps > 0 else None
    return {"sale": required_sale, "sale_equation": sale_equation, "pe": required_pe}


def required_eps_growth(start_eps, price, rate, payouts, exit_pe):
    """Constant EPS CAGR at fixed annual payout fractions and a fixed positive exit multiple."""
    start_eps = finite(start_eps, "起点 EPS", minimum=0, strict=True)
    price = finite(price, "测试买价", minimum=0, strict=True)
    rate = finite(rate, "目标收益", minimum=-1, strict=True)
    multiple = finite(exit_pe, "退出 PE", minimum=0, strict=True)
    flows = [finite(p, "派息率", minimum=0) for p in payouts]
    if not flows:
        raise ValueError("至少需要一年派息率")
    flows[-1] += multiple
    # x = (1 + growth) / (1 + rate). Terminal proceeds alone bound the positive root.
    low, high = 0.0, (price / start_eps / flows[-1]) ** (1 / len(flows))
    for _ in range(80):
        mid = (low + high) / 2
        value = 0.0
        for flow in reversed(flows):
            value = (value + flow) * mid
        if value * start_eps < price:
            low = mid
        else:
            high = mid
    return (low + high) / 2 * (1 + rate) - 1


def required_stable_cash(sale, cost, transition, *, exit_shares, exit_fx, net_equity, earnings=None):
    """Reverse a sale requirement without assuming R or building a forward valuation."""
    cost = finite(cost, "股权资本成本 k", minimum=PERPETUAL_GROWTH, strict=True)
    transition = tuple(finite(value, "过渡期现金流") for value in transition)
    operating = (finite(sale, "所需卖价", minimum=0) * finite(exit_shares, "退出股数", minimum=0, strict=True)
                 * finite(exit_fx, "退出汇率", minimum=0, strict=True) - finite(net_equity, "退出净权益 Z"))
    required = ((operating - present_value(transition, cost)) * (1 + cost) ** len(transition)
                * (cost - PERPETUAL_GROWTH))
    result = {"fcfe_equation": required, "stable_fcfe": max(0.0, required), "new_equity_return": None}
    if required <= 0:
        result["status"] = "已覆盖所需卖价，无正现金流门槛"
    elif earnings is None:
        result["status"] = "同一稳定年盈利 E 待核验，暂不反推 R"
    elif required >= finite(earnings, "稳定年盈利 E") or isclose(required, earnings, rel_tol=1e-12):
        result["status"] = "所需现金不低于盈利，有限 R 下无法自筹正增长并达标"
    else:
        result["status"] = "所需再投资率 b = 1 − F需 / E，R需 = g / b"
        result["new_equity_return"] = PERPETUAL_GROWTH / (1 - required / earnings)
    return result


def reverse_price(path, price, target, *, cash=None, terminal=None):
    """Hold the path fixed; change only the exit value or one explicit earnings driver."""
    results = required_exit(path.dividends, price, target, path.eps[-1])
    results.update(stable_fcfe=None, new_equity_return=None)
    if cash is not None:
        terminal = cash.terminal
    if terminal is None and path.exit_pe is not None and path.exit_pe > 0:
        last_payout = path.dividends[-1] / path.eps[-1]
        if all(eps > 0 for eps in path.eps):
            results["first_eps"] = price * path.eps[0] / path.value(target)
        results["last_eps"] = max(0.0, (price - present_value(path.dividends[:-1], target))
                                  * (1 + target) ** path.years / (path.exit_pe + last_payout))
        results["fixed_dividends_eps"] = results["sale"] / path.exit_pe
    if terminal is not None:
        results.update(required_stable_cash(
            results["sale"], terminal.cost, terminal.transition, earnings=terminal.earnings,
            exit_shares=cash.exit_shares if cash else 1, exit_fx=cash.exit_fx if cash else 1,
            net_equity=cash.net_equity if cash else 0,
        ))
    return results


def wait_one_year(path, price, target, alternative):
    price = finite(price, "测试买价", minimum=0, strict=True)
    alternative = finite(alternative, "替代收益率", minimum=-1, strict=True)
    remaining = present_value(path.dividends[1:-1] + (path.dividends[-1] + path.sale,), target) if path.years > 1 else None
    return {
        "breakeven": price * (1 + alternative) - path.dividends[0],
        "remaining_target": remaining,
        "whole_period_target": remaining * (1 + alternative) / (1 + target) if remaining is not None else None,
    }
