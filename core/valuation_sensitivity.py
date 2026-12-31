"""Diagnostics on operating paths. No accumulated cash is added to exit value."""

from dataclasses import replace

from core.stock_valuation import Path
from core.valuation_comparison import return_at_cost
from core.valuation_forecast import projected_terminal


def cash_differences(plan):
    total = peak = 0.0
    for year in plan:
        net = None if year.available is None else year.available - year.dividend
        if net is None or total is None:
            total = peak = None
        else:
            total += net
            peak = max(peak, -total)
        yield net, total, peak


def price_plan(plan, config, scale, cost):
    eps = tuple(y.eps * scale for y in plan)
    dividends = tuple(y.dividend * scale for y in plan)
    terminal = projected_terminal(eps[-1], cost, return_at_cost(config, cost), plan)
    return Path(eps, dividends, terminal.value)


def policy_paths(inputs, config, scale):
    drivers = inputs.drivers
    policies = [('本次采用', drivers.dividend_growth_cap, config.payout),
                ('固定 DPS 上限', 0, config.payout), ('DPS 上限年增 1%', .01, config.payout),
                ('DPS 上限年增 5%', .05, config.payout), ('取消 DPS 上限', None, config.payout),
                ('实际停派', None, 0)]
    for label, cap, payout in policies:
        if label != '本次采用' and cap is not None and drivers.last_dps is None:
            continue
        for key in ('base', 'conservative'):
            if label == '本次采用':
                plan = config.plans[key]
            else:
                if key in config.growth_overrides or key not in drivers.demand:
                    continue
                variant = replace(drivers, dividend_growth_cap=cap)
                plan = variant.project(config.years, payout, {}, scenarios=(key,))[key]
            yield label, key, plan, price_plan(plan, config, scale, config.cost)
