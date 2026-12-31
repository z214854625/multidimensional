"""Frozen inputs from the supplied Tencent illustration, not a live forecast."""

from core.stock_valuation import (
    CashYear, Terminal, depreciation_before_profit_ratio, profit_after_depreciation,
)


PRICE = 359.0
SHARES = 665.19 / 7.227
FX = 0.85545
REVENUE = (8824.18, 9442.30, 10038.85, 10598.13, 11104.87)
COST = (1800, 1600, 1500, 1450, 1450)
OLD_DEPRECIATION = (650, 590, 530, 440, 300)
PREPAYMENT = (300, 100, 0, 0, 0)
ASSUMPTIONS = {
    "base": (0.06, 0.12, 0.10, 1.0, 0.16),
    "repair": (0.12, 0.12, 0.10, 1.0, 0.16),
    "conservative": (0.03, 0.10, 0.10, 1.0, 0.16),
    "stress": (0.0, 0.08, 0.11, 0.5, 0.10),
}


def tencent_fixed_inputs():
    eps = tuple(
        revenue * margin / SHARES / FX
        for revenue, margin in zip(REVENUE[:-1], (0.30, 0.31, 0.32, 0.32))
    ) + (45.131657,)
    return eps, tuple(value * 0.16 for value in eps), 10.6


def tencent_cash_inputs(scenario):
    savings_rate, new_return, cost, realization, payout = ASSUMPTIONS[scenario]
    prior_revenue = 8184.37
    tax = 0.20
    ratio = depreciation_before_profit_ratio(2632.50, 418.77, tax, prior_revenue)
    years = []
    for i, revenue in enumerate(REVENUE):
        equipment = sum(COST[max(0, i - 5):i])  # Paid at year-end and in service the following year.
        depreciation = OLD_DEPRECIATION[i] + equipment / 5
        profit = profit_after_depreciation(revenue, ratio, equipment * savings_rate, depreciation, tax)
        years.append(CashYear(
            profit, profit * 0.85, depreciation, COST[i], (revenue - prior_revenue) * 0.10 + PREPAYMENT[i],
            0, 0, SHARES, SHARES, FX, max(profit, 0) * payout, 0, 0,
        ))
        prior_revenue = revenue
    # The first stable year's operating forecast grows revenue 3% in the example;
    # that is independent of the 1% perpetual growth after it.
    equipment = sum(COST)
    stable_earnings = 0.85 * profit_after_depreciation(11438.02, ratio, equipment * savings_rate, equipment / 5, tax)
    return years, Terminal(stable_earnings, cost, new_return), {
        "opening_balance": 0.0, "realization": realization, "independent_assets": 0.0,
        "exit_shares": SHARES, "exit_fx": FX,
    }
