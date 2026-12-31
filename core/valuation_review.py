"""Checks that distinguish a documented B valuation from an illustrative calculation."""

from dataclasses import dataclass
from math import isclose

from core.stock_valuation import PERPETUAL_GROWTH, BudgetYear, finite


HISTORY_PERIODS = ("最近完整财年", "本期已披露累计")
RATE_TOLERANCE = 0.001  # 0.1 percentage point, allowing for rounded budgets.


@dataclass(frozen=True)
class HistoryCheck:
    period: str
    profit: float
    budget: BudgetYear
    operating_cash: float
    operating_adjustment: float

    def __post_init__(self):
        finite(self.operating_cash, "经营现金流净额")
        finite(self.operating_adjustment, "经营现金流口径补差")

    @property
    def from_operations(self):
        return self.operating_cash - self.budget.capex + self.budget.borrowing + self.operating_adjustment

    @property
    def matched(self):
        return isclose(self.budget.fcfe, self.from_operations, rel_tol=1e-6, abs_tol=1e-6)


def stability_checks(cash):
    if not cash.budgets:
        return ()
    first, second = cash.budgets[-2:]
    g, b = PERPETUAL_GROWTH, cash.terminal.reinvestment_rate
    checks = (
        ("Y+2 盈利增速", second.earnings / first.earnings - 1, g),
        ("Y+2 现金流增速", second.fcfe / first.fcfe - 1 if first.fcfe > 0 else None, g),
        ("Y+1 净再投资率", first.investment_rate, b),
        ("Y+2 净再投资率", second.investment_rate, b),
    )
    return tuple((label, actual, expected, actual is not None and abs(actual - expected) <= RATE_TOLERANCE)
                 for label, actual, expected in checks)


@dataclass(frozen=True)
class ReviewEvidence:
    shares: str = ""
    cash_flow: str = ""
    stability: str = ""
    history: tuple[HistoryCheck, ...] = ()
    confirmed: bool = False
    minimum_transition: int = 0
    example: bool = False

    def pending(self):
        missing = []
        if self.example:
            missing.append("腾讯旧版等效股数、85% 盈利比例和直接进入永续期仅供演示")
        for source, item in (
            (self.shares, "股本、摊薄分子与分红归属依据"),
            (self.cash_flow, "现金税、融资、留存余额与独立资产去重依据"),
            (self.stability, "更新周期、杠杆、k 与 R 的可持续性依据"),
        ):
            if not source.strip().strip("_") or any(word in source for word in ("待核验", "未核实", "待验证", "缺少依据")):
                missing.append(item)
        history = {row.period: row for row in self.history}
        for period in HISTORY_PERIODS:
            if period not in history:
                missing.append(f"{period}现金流对账未完成")
            elif not history[period].matched:
                missing.append(f"{period}利润法与经营现金流法不符")
        if not self.confirmed and not self.example:
            missing.append("尚未确认核验资料与本次各情景一致")
        return missing

    def scenario_pending(self, cash):
        missing = []
        if any("recurring_cost" not in row for row in cash.ledger):
            missing.append("N 到 E 未逐项核对")
        if any(row["book_tax"] is None or row["cash_tax"] is None for row in cash.ledger):
            missing.append("已计所得税与现金税未逐年核对")
        if not cash.fixed_ownership and any(row.get("offset_cost") or row["offset_buybacks"] for row in cash.ledger):
            missing.append("股数或资金权利有变化，不能直接沿用固定股数的抵消稀释调节")
        if not cash.budgets:
            missing.append("缺少退出后逐年预算及 Y+1、Y+2 稳定期检验")
        else:
            if len(cash.terminal.transition) < self.minimum_transition:
                missing.append("过渡期未覆盖所需更新周期")
            if any(row.earnings <= 0 or row.fcfe <= 0 for row in cash.budgets[-2:]):
                missing.append("两个稳定年盈利和现金流须为正")
            missing.extend(f"{label}不符合稳定假设" for label, _, _, ok in stability_checks(cash) if not ok)
        return missing
