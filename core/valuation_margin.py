"""Counterfactual operating paths, holding sales demand and capital assumptions fixed."""

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from core.stock_valuation import Path
from core.valuation_forecast import Drivers, projected_terminal

if TYPE_CHECKING:
    from core.valuation_screen import ScreenConfig


def latest_margin(periods):
    current = periods[-1]
    sales, profit = current.revenue, current.recurring
    if sales is None or profit is None:
        return None
    if current.quarter != 1:
        if len(periods) < 2:
            return None
        previous = periods[-2]
        if (previous.quarter != current.quarter - 1 or not 65 <= (current.end - previous.end).days <= 117
                or previous.revenue is None or previous.recurring is None):
            return None
        sales -= previous.revenue
        profit -= previous.recurring
    return profit / sales if sales > 0 else None


@dataclass(frozen=True)
class MarginStudy:
    drivers: Drivers
    config: "ScreenConfig"
    scale: float

    @property
    def original(self):
        return self.config.plans['conservative'][-1].margin

    @property
    def capped(self):
        return min(self.original, self.config.plans['base'][-1].margin)

    def plan(self, margin):
        """Recompute operating constraints and both transition years, not a fixed PE."""
        if margin <= 0:
            raise ValueError('非正利润率不适用正盈利终值')
        cfg = self.config
        return self.drivers.project(cfg.years, cfg.payout, {}, scenarios=('conservative',),
                                    conservative_end=margin)['conservative']

    def rerun(self, margin):
        cfg = self.config
        plan = self.plan(margin)
        eps = tuple(row.eps * self.scale for row in plan)
        dividends = tuple(row.dividend * self.scale for row in plan)
        terminal = projected_terminal(eps[-1], cfg.cost, cfg.new_return, plan)
        return Path(eps, dividends, terminal.value)

    def boundaries(self, price, *, recovery=False):
        # This calculation is detail-only. Share grid paths between the two return requirements.
        upper = self.drivers.outlook.paths['conservative'].margin
        path = lru_cache(maxsize=128)(self.rerun)
        grid = [upper * i / 32 for i in range(1, 33)]
        if recovery:
            # Separate diagnostic only; never relax the automatic conservative scenario.
            ceiling = max(upper, 1.0)
            grid = [upper + (ceiling - upper) * i / 32 for i in range(33)]
        for label, rate in (('保守底线', self.config.floor), ('统一目标', self.config.target)):
            values = [path(m).value(rate) for m in grid]
            if any(b < a - 1e-9 for a, b in zip(values, values[1:])):
                yield label, rate, None, None, '采样非单调，需人工复核'
            elif values[-1] < price:
                yield label, rate, None, None, '诊断上限仍不达标' if recovery else '起点净利率上限仍不达标'
            elif values[0] >= price:
                yield label, rate, None, None, '无需突破起点上限' if recovery else '最低采样点已达标，未定位临界值'
            else:
                i = next(i for i, value in enumerate(values) if value >= price)
                low, high = grid[i - 1], grid[i]
                for _ in range(32):
                    mid = (low + high) / 2
                    if path(mid).value(rate) >= price:
                        high = mid
                    else:
                        low = mid
                yield label, rate, high, path(high).eps[-1], '保守路径临界值'
