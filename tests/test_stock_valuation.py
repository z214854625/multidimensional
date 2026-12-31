from dataclasses import replace

import pytest

from core.stock_valuation import (
    PERPETUAL_GROWTH, SCENARIOS, BudgetYear, CashYear, EarningsAdjustments, Path, ScenarioWeights, Terminal,
    depreciation_before_profit_ratio, five_prices, fixed_multiple, holding_period_repair, linked_cash_flow,
    profit_after_depreciation, required_eps_growth, required_exit, required_stable_cash, reverse_price, wait_one_year,
)
from core.valuation_examples import FX, PRICE, SHARES, tencent_cash_inputs, tencent_fixed_inputs
from core.valuation_review import HISTORY_PERIODS, HistoryCheck, ReviewEvidence, stability_checks


def test_tencent_fixed_multiple_matches_the_template():
    path = fixed_multiple(*tencent_fixed_inputs())
    assert path.sale == pytest.approx(478.40, abs=0.01)
    assert path.value(0.08) == pytest.approx(350.83, abs=0.01)
    assert path.returns(PRICE)["irr"] == pytest.approx(0.0749, abs=0.0001)
    assert reverse_price(path, PRICE, 0.08)["pe"] == pytest.approx(10.87, abs=0.01)


def test_tencent_linked_example_with_one_percent_perpetual_growth():
    cases = {}
    for name in SCENARIOS:
        years, terminal, settings = tencent_cash_inputs(name)
        cases[name] = linked_cash_flow(years, terminal, **settings)
    base = cases["base"]
    assert PERPETUAL_GROWTH == 0.01
    assert base.ledger[1]["depreciation"] == 950
    assert base.ledger[1]["profit"] == pytest.approx(2750.02, abs=0.01)
    assert base.ledger[-1]["balance"] == pytest.approx(7162.38, abs=0.01)
    assert base.terminal.reinvestment_rate == pytest.approx(1 / 12)
    assert base.terminal.first_fcfe == pytest.approx(2782.59 * (1 - 1 / 12), abs=0.01)
    assert base.path.sale == pytest.approx(450.91, abs=0.01)
    assert base.path.returns(359)["irr"] == pytest.approx(0.06139, abs=1e-5)
    values = five_prices({key: result.path for key, result in cases.items()}, 0.08, 0.06)
    assert values == pytest.approx({"base": 329.93485, "repair": 363.84782, "dual": 329.93485,
                                    "stress": 232.14959, "combined": None})
    repair = cases["repair"]
    holding = holding_period_repair(base, repair)
    assert holding.dividends == repair.path.dividends
    assert holding.sale == pytest.approx((base.terminal.value + repair.net_equity) / SHARES / FX)
    assert holding.value(.08) == pytest.approx(335.830755)
    assert holding_period_repair(base, base) == base.path
    comparison = base.compare_fcfe(SHARES, FX, 0)
    assert comparison["b"] == pytest.approx(base.path.value(.10))
    assert comparison["difference"] == pytest.approx(8.253144)
    assert comparison["c"] == pytest.approx(comparison["fcfe"] + comparison["terminal"])


def test_threshold_uses_conservative_floor_and_weights_do_not_average_irr():
    paths = {key: Path((4, 4), (1, 1), sale) for key, sale in zip(SCENARIOS, (60, 80, 50, 30))}
    target, floor = 0.08, 0.06
    output = five_prices(paths, target, floor)
    assert output["dual"] == pytest.approx(paths["conservative"].value(floor))
    assert five_prices(paths, target)["dual"] is None
    assert five_prices({"base": paths["base"]}, target, floor)["dual"] is None
    assert output["combined"] is None
    changed = five_prices(paths, target, 0.20)
    assert changed.pop("dual") < output.pop("dual")
    assert changed == output
    alt = dict(zip(SCENARIOS, (0.2, 0.1, 0.5, 0.2)))
    weights = ScenarioWeights(dict.fromkeys(SCENARIOS, 0.25), "test evidence", "2026-12-29", alt)
    assert five_prices(paths, target, floor, weights)["combined"] == pytest.approx(sum(
        path.value(target) for path in paths.values()
    ) / 4)
    with pytest.raises(ValueError, match="100%"):
        five_prices(paths, target, floor, replace(weights, values=dict.fromkeys(SCENARIOS, 0.20)))
    with pytest.raises(ValueError, match="依据"):
        five_prices(paths, target, floor, replace(weights, source=""))
    with pytest.raises(ValueError, match="替代权重"):
        five_prices(paths, target, floor, replace(weights, alternate=None))
    with pytest.raises(ValueError, match="替代权重"):
        five_prices(paths, target, floor, replace(weights, alternate=weights.values))
    with pytest.raises(ValueError, match="100%"):
        five_prices(paths, target, floor, replace(weights, alternate={**alt, "base": 0.1}))
    _, alternate = weights.compare({name: path.value(target) for name, path in paths.items()})
    assert alternate == pytest.approx(sum(paths[key].value(target) * alt[key] for key in SCENARIOS))


def test_price_changes_irr_and_required_sale_not_path_limit():
    path = Path((2.0, 3.0, 4.0), (0.5, 0.7, 0.9), 75)
    limit = path.value(0.08)
    assert path.returns(limit)["irr"] == pytest.approx(0.08)
    assert path.returns(limit * 1.2)["irr"] < 0.08
    assert reverse_price(path, limit, 0.08)["sale"] == pytest.approx(75)
    assert reverse_price(path, limit / 2, 0.08)["first_eps"] == pytest.approx(path.eps[0] / 2)
    assert reverse_price(path, limit, 0.08)["last_eps"] == pytest.approx(4)
    changed = reverse_price(path, limit * 1.2, .08)
    assert changed["fixed_dividends_eps"] == pytest.approx(changed["sale"] / path.exit_pe)
    assert changed["fixed_dividends_eps"] > changed["last_eps"]
    assert path.value(0.08) == limit
    wait = wait_one_year(path, limit, 0.08, 0.02)
    assert wait["breakeven"] == pytest.approx(limit * 1.02 - 0.5)
    assert wait["remaining_target"] == pytest.approx(0.7 / 1.08 + 75.9 / 1.08**2)
    assert wait["whole_period_target"] == pytest.approx(wait["remaining_target"] * 1.02 / 1.08)
    assert Path((0,), (0,), 0).returns(1)["irr"] is None


def test_required_growth_reproduces_002463_fixed_assumptions_and_handles_declines():
    for k, r, expected in [
        (0.015313 + 1.406869 * 0.0514, 0.54254798, (0.1494, 0.1281)),
        (0.10, 0.15, (0.1924, 0.1703)),
    ]:
        pe = Terminal(1.01, k, r).value
        for rate, cagr in zip((0.08, 0.06), expected):
            growth = required_eps_growth(3.407973, 66.29, rate, (0.33351109,) * 5, pe)
            assert growth == pytest.approx(cagr, abs=0.00005)
            eps = tuple(3.407973 * (1 + growth) ** year for year in range(1, 6))
            path = fixed_multiple(eps, [e * 0.33351109 for e in eps], pe)
            assert path.value(rate) == pytest.approx(66.29)
    assert required_eps_growth(2, 10, 0.1, (0,), 10) == pytest.approx(-0.45)
    with pytest.raises(ValueError, match="派息率"):
        required_eps_growth(2, 10, 0.1, (), 10)


def test_cash_year_caps_dividends_validates_funding_and_does_not_double_count_fcfe():
    sample = CashYear(6, 5, 3, 4, 1, 1, 0, 2, 2, 1, 6, 0, 0, new_borrowing=1)
    terminal = Terminal(8, 0.10, 0.20, (6, 7))
    arguments = {"opening_balance": 0, "realization": 0.5, "independent_assets": 1, "exit_shares": 2, "exit_fx": 1}
    result = linked_cash_flow([sample], terminal, **arguments)
    assert result.ledger[0]["fcfe"] == 4
    assert result.ledger[0]["paid"] == 3
    assert result.path.dividends == (1.5,)
    assert result.net_equity == 1.5
    t = 6 / 1.1 + 7 / 1.1**2 + 8 * (1 - .01 / .2) / (.10 - .01) / 1.1**2
    assert result.path.sale == pytest.approx((t + 1.5) / 2)
    assert result.fcfe_check(2, 1, independent_assets_today=0) == pytest.approx((4 + t) / 1.1 / 2)
    reverse = reverse_price(result.path, result.path.value(.08), .08, cash=result)
    assert reverse["stable_fcfe"] == pytest.approx(terminal.first_fcfe)
    assert reverse["new_equity_return"] == pytest.approx(terminal.return_on_new_equity)
    with pytest.raises(ValueError, match="资金缺口"):
        linked_cash_flow([replace(sample, capex=10)], terminal, **arguments)
    funded = linked_cash_flow([replace(sample, capex=10, funding_sources=4)], terminal, **arguments)
    with pytest.raises(ValueError, match="权利"):
        funded.fcfe_check(2, 1, independent_assets_today=0)
    with pytest.raises(ValueError, match="资本成本"):
        Terminal(8, 0.01, 0.20)
    with pytest.raises(ValueError, match="投资回报"):
        Terminal(8, 0.1, 0.01)


SIMPLE_YEAR = CashYear(8, 8, 0, 0, 0, 0, 0, 1, 1, 1, 20, 0, 0)
SETTINGS = dict(opening_balance=0, realization=1, independent_assets=0, exit_shares=1, exit_fx=1)


def test_excludes_gross_borrowing_without_restoring_principal_repaid():
    year = replace(SIMPLE_YEAR, borrowing=6, new_borrowing=10)
    term = Terminal(12, .1, .2, (3, 4))
    case = linked_cash_flow([year], term, **SETTINGS)
    row = case.ledger[0]
    assert (row["available"], row["repayment"], row["paid"], row["actual_balance"]) == (14, 4, 4, 10)
    assert reverse_price(case.path, 100, .08, cash=case)["stable_fcfe"] == pytest.approx(9.5796)
    assert linked_cash_flow([year], term, **SETTINGS, allow_borrowed_dividends=True).ledger[0]["paid"] == 14
    with pytest.raises(ValueError, match="新增借款"):
        linked_cash_flow([replace(year, new_borrowing=None)], term, **SETTINGS)
    with pytest.raises(ValueError, match="偿还本金"):
        linked_cash_flow([replace(year, new_borrowing=4)], term, **SETTINGS)


def test_two_ledgers_keep_payment_constraints_separate_from_settlement_and_tax():
    bridge = EarningsAdjustments(2, 3, 4, 2, 1, offset_cost=10)
    year = replace(SIMPLE_YEAR, profit=100, earnings=None, adjustments=bridge, tax_adjustment=-2,
                   diluted_adjustment=-4, diluted_shares=3, dividend_shares=2, fx=2, dividend_fx=1.5,
                   actual_adjustment=3, reserve_increase=5, priority_uses=25, restricted_funds=10,
                   buybacks=15, offset_buybacks=12, funding_uses=3, valuation_adjustment=-1,
                   planned_dividends=200, dividend_tax=.2)
    case = linked_cash_flow([year, year], Terminal(12, .1, .2), **SETTINGS, opening_adjustment=2)
    first, second = case.ledger
    assert (first["numerator"], first["eps"], first["earnings"], first["fcfe"]) == (96, 16, 90, 88)
    assert (first["actual_fcfe"], first["available"], first["limit"], first["paid"]) == (101, 96, 61, 61)
    assert first["dividend"] == pytest.approx(61 / 2 / 1.5 * .8)
    assert (first["actual_balance"], first["balance"]) == (17, 20)
    assert (second["opening_balance"], second["actual_balance"], second["balance"]) == (17, 17, 21)
    assert case.net_equity == 21
    quoted = replace(year, quoted_dividend=8, dividend_tax=.1)
    updated = linked_cash_flow([quoted], case.terminal, **SETTINGS).ledger[0]
    assert updated["paid"] == first["paid"]
    assert updated["dividend"] == pytest.approx(8 * 61 / 200 * .9)
    with pytest.raises(ValueError, match="资金缺口"):
        linked_cash_flow([replace(year, buybacks=50)], case.terminal, **SETTINGS)


def test_non_operating_profit_is_not_scaled_with_revenue():
    m = depreciation_before_profit_ratio(100, 20, .2, 1000, separate_after_tax=16)
    assert m == pytest.approx(.1)
    assert profit_after_depreciation(2000, m, 10, 30, .2, 2, separate_after_tax=5) == pytest.approx(191)


def test_reverse_price_separates_covered_and_unattainable_including_transition():
    term = Terminal(9, .1, .2, (11,))
    case = linked_cash_flow([SIMPLE_YEAR], term, **SETTINGS)
    covered = reverse_price(case.path, 10, 0, cash=case)
    assert covered["fcfe_equation"] < 0 and covered["stable_fcfe"] == 0
    assert covered["new_equity_return"] is None and "已覆盖" in covered["status"]
    for price in (8 + 10 + 9 / .09 / 1.1, 1000):
        impossible = reverse_price(case.path, price, 0, cash=case)
        assert impossible["new_equity_return"] is None and "无法" in impossible["status"]
    direct = linked_cash_flow([SIMPLE_YEAR], replace(term, transition=()), **SETTINGS)
    match = reverse_price(direct.path, direct.path.value(.08), .08, cash=direct)
    assert match["new_equity_return"] == pytest.approx(.2)


def test_reverse_without_forward_assumptions_or_stable_earnings():
    exit_result = required_exit((4,), 100, .08)
    assert exit_result["sale"] == pytest.approx(104)
    assert exit_result["pe"] is None
    stable = required_stable_cash(exit_result["sale"], .1, (3, 4), exit_shares=1, exit_fx=1, net_equity=10)
    assert stable["stable_fcfe"] == pytest.approx(9.5796)
    assert stable["new_equity_return"] is None and "待核验" in stable["status"]
    assert required_exit((50,), 10, .08)["sale"] == 0


def test_cash_tax_shield_and_personal_tax_are_independent():
    year = replace(SIMPLE_YEAR, book_tax=3, cash_tax=4, dividend_tax=.25)
    cash = linked_cash_flow([year], Terminal(10, .1, .1), **SETTINGS)
    assert cash.ledger[0]["tax_adjustment"] == -1
    assert cash.ledger[0]["paid"] == 7
    assert cash.path.dividends == (5.25,)
    with pytest.raises(ValueError, match="重复调整税差"):
        linked_cash_flow([replace(year, tax_adjustment=-1)], cash.terminal, **SETTINGS)
    with pytest.raises(ValueError, match="资本付款"):
        BudgetYear(1, 0, -2, 0, 0, 0)


def test_history_and_stable_budget_are_required_even_with_manual_confirmation():
    first = BudgetYear(100, 5, 15, 0, 0, 0)
    second = BudgetYear(101, 5, 15.1, 0, 0, 0)
    history = tuple(HistoryCheck(period, 100, first, 105, 0) for period in HISTORY_PERIODS)
    review = ReviewEvidence("股本", "现金流", "稳定期", history, True, minimum_transition=1)
    term = Terminal(100, .1, .1, (90,))
    year = replace(SIMPLE_YEAR, earnings=None, adjustments=EarningsAdjustments(0, 0, 0, 0, 0),
                   book_tax=1, cash_tax=1)
    case = linked_cash_flow([year], term, **SETTINGS, budgets=(first, first, second))
    assert case.path.years == 1 and case.path.dividends == (8,)
    assert term.value == pytest.approx((90 + 100 / .1) / 1.1)
    assert all(check[-1] for check in stability_checks(case))
    assert not review.pending() and not review.scenario_pending(case)
    assert replace(review, shares=" ").pending()
    assert replace(review, shares="待核验").pending()
    assert replace(review, history=(history[0], replace(history[1], operating_cash=100))).pending()
    assert replace(review, example=True).pending()
    assert replace(review, minimum_transition=2).scenario_pending(case)
    assert review.scenario_pending(linked_cash_flow([year], term, **SETTINGS))
    failing = linked_cash_flow([year], term, **SETTINGS, budgets=(first, first, replace(second, capex=25)))
    assert any("现金流增速" in issue for issue in review.scenario_pending(failing))
    assert any("净再投资率" in issue for issue in review.scenario_pending(failing))
    diluted = replace(year, diluted_shares=2, adjustments=replace(year.adjustments, offset_cost=1))
    mixed = linked_cash_flow([diluted], term, **SETTINGS, budgets=case.budgets)
    assert any("固定股数" in issue for issue in review.scenario_pending(mixed))
    with pytest.raises(ValueError, match="同一份"):
        linked_cash_flow([year], replace(term, transition=(89,)), **SETTINGS, budgets=(first, first, second))
