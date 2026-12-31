"""Counterfactual prices derived from the same operating paths as the regular screen."""

from dataclasses import dataclass, replace
from math import nextafter

from core.stock_valuation import PERPETUAL_GROWTH, Path, finite, present_value
from core.valuation_forecast import projected_terminal, zero_growth_transition


CONVERSIONS = (1.0, 0.9, 0.8)
FLAT_STARTS = {"flat": "已实现 TTM", "flat_normal": "正常化代理", "flat_forecast": "全年补全预测"}
BENCHMARKS = {
    "threshold": "常规双门槛",
    "zero_g": "仅永续增长归零",
    "zero_dividend": "仅分红贡献归零",
    **{f"both_{c * 100:.0f}": f"双零门槛 · λ {c:.0%}" for c in CONVERSIONS},
    **{f"{key}_{c * 100:.0f}": f"{label}零增长 · λ {c:.0%}"
       for key, label in FLAT_STARTS.items() for c in CONVERSIONS},
}


def benchmark_labels(independent):
    if independent:
        return BENCHMARKS
    return {key: label.replace("已实现 TTM", "年报 EPS ") for key, label in BENCHMARKS.items()
            if not key.startswith(("robust", "flat_normal_", "flat_forecast_"))}


def screen_labels(independent):
    labels = {**benchmark_labels(independent), "uniform_target": "统一目标收益门槛"}
    labels.update({f"fixed_k_{i}": f"固定 k={i}% 双门槛" for i in (6, 8, 10)})
    if independent:
        labels["window_k8"] = "多窗口＋固定 k=8% 门槛"
        labels.update(margin_cap="利润率约束双门槛", margin_target="统一目标＋利润率约束门槛",
                      margin_robust="利润率＋多窗口稳健门槛",
                      margin_robust_target="统一目标＋利润率＋多窗口稳健门槛")
        labels.update(robust="多窗口资本成本稳健门槛", robust_target="统一目标收益 + 多窗口稳健门槛")
    return labels


def relative_gap(stock, benchmark):
    limit = stock[benchmark]
    if getattr(limit, "ndim", 0) == 0 and (limit is None or not limit > 0):
        return None
    return (stock["price"] - limit) / limit


def zero_growth_flows(last_eps, conversion, plan):
    if not plan:
        return ()
    scale = last_eps / plan[-1].eps
    return tuple(flow * scale for _, _, flow in zero_growth_transition(plan[-1], conversion))


def zero_growth_sale(last_eps, cost, conversion, plan=None):
    """No post-sale EPS growth or growth reinvestment; R is deliberately absent."""
    cost = finite(cost, "股权资本成本 k", minimum=0, strict=True)
    conversion = finite(conversion, "稳定现金转化率", minimum=0, strict=True, maximum=1)
    last_eps = finite(last_eps, "末年 EPS", minimum=0, strict=True)
    stable = last_eps * conversion / cost
    flows = zero_growth_flows(last_eps, conversion, plan)
    return present_value(flows, cost) + stable / (1 + cost) ** len(flows)


@dataclass(frozen=True)
class Comparison:
    paths: dict[str, Path]
    target: float
    floor: float
    conversion: float | None = None

    @property
    def base_price(self):
        return self.paths["base"].value(self.target)

    @property
    def floor_price(self):
        return self.paths.get("conservative", self.paths["base"]).value(self.floor)

    @property
    def limit(self):
        # Flat earnings is a single reference discounted at the target, not a dual hurdle.
        if "conservative" not in self.paths:
            return self.base_price
        return min(self.base_price, self.floor_price)


def comparison_paths(start_eps, config, paths, *, fx=None):
    ordinary = {key: paths[key] for key in ("base", "conservative", "stress")}
    zeros = (0.0,) * config.years

    def without_receipts(source):
        return {key: replace(path, dividends=zeros) for key, path in source.items()}

    def compare(source, conversion=None):
        return Comparison(source, config.target, config.floor, conversion)

    results = {"threshold": compare(ordinary), "zero_dividend": compare(without_receipts(ordinary))}
    flat_starts = {"flat": start_eps}
    if config.flat_eps is not None:
        scale = config.scale(start_eps, fx)
        flat_starts = {key: value * scale for key, value in config.flat_eps.items() if value is not None and value > 0}
    for conversion in CONVERSIONS:
        flat_exit = {}
        for key, path in ordinary.items():
            plan = config.plans[key] if config.plans else None
            sale = zero_growth_sale(path.eps[-1], config.cost, conversion, plan)
            flat_exit[key] = replace(path, sale=sale)
        if conversion == 1:
            results["zero_g"] = compare(flat_exit, conversion)
        results[f"both_{conversion * 100:.0f}"] = compare(without_receipts(flat_exit), conversion)
        for key, earnings in flat_starts.items():
            flat = Path((earnings,) * config.years, zeros, zero_growth_sale(earnings, config.cost, conversion))
            results[f"{key}_{conversion * 100:.0f}"] = compare({"base": flat}, conversion)
    return {key: results[key] for key in BENCHMARKS if key in results}


def return_at_cost(config, cost):
    return cost if config.return_linked else config.new_return


def reprice(config, paths, cost, stable_return, keys=None):
    result = {}
    for key in keys or paths:
        path = paths[key]
        plan = config.plans[key] if config.plans else None
        result[key] = replace(path, sale=projected_terminal(path.eps[-1], cost, stable_return, plan).value)
    return result


def uniform_limit(paths, config):
    return min(paths[key].value(config.target) for key in ("base", "conservative"))


def dual_limit(paths, config):
    return min(paths["base"].value(config.target), paths["conservative"].value(config.floor))


def critical_cost(price, config, paths):
    """Largest k that clears both hurdles without changing the holding-period flows."""
    def threshold(cost):
        return dual_limit(reprice(config, paths, cost, return_at_cost(config, cost), ("base", "conservative")), config)

    low, high = nextafter(PERPETUAL_GROWTH, 1.0), max(1.0, config.cost)
    if threshold(low) < price:
        return None, "在 k > g 的允许区间内也无法达标"
    if threshold(high) >= price:
        return None, f"k 到达 {high:.0%} 仍通过，未在测试范围内触及临界值"
    for _ in range(52):
        mid = (low + high) / 2
        if threshold(mid) >= price:
            low = mid
        else:
            high = mid
    return low, "报价等于双门槛；k 再上升则不通过"


def joint_stress(config, start_eps, fx=None):
    if not config.joint_plan:
        return None
    scale = config.scale(start_eps, fx)
    eps = tuple(y.eps * scale for y in config.joint_plan)
    dividends = tuple(y.dividend * scale for y in config.joint_plan)
    cost = max(config.cost + 0.01, 0.08)
    # No upward adjustment to stable profitability offsets the adverse risk test.
    terminal = projected_terminal(eps[-1], cost, config.new_return, config.joint_plan)
    return Path(eps, dividends, terminal.value), terminal


def return_bridge(price, start_eps, path, rate):
    """Change EPS first, so the PE contribution includes the interaction term."""
    initial_pe = price / start_eps
    earnings_factor = path.eps[-1] / start_eps
    capped = replace(path, sale=min(path.sale, initial_pe * path.eps[-1]))
    return {
        "initial_pe": initial_pe, "exit_pe": path.exit_pe, "pe_change": path.exit_pe / initial_pe - 1,
        "earnings_contribution": earnings_factor - 1, "pe_contribution": path.sale / price - earnings_factor,
        "dividend_contribution": sum(path.dividends) / price,
        "no_expansion_irr": capped.returns(price)["irr"], "no_expansion_pass": capped.value(rate) >= price,
    }
