"""Conditional stock screen; the quote is only compared after the threshold is computed."""

from dataclasses import dataclass, field, replace
from math import isclose

import pandas as pd

from core.stock_valuation import PERPETUAL_GROWTH, SCENARIOS, Path, Terminal, finite, five_prices
from core.valuation_comparison import (
    BENCHMARKS, comparison_paths, dual_limit, uniform_limit, joint_stress, relative_gap, reprice, return_at_cost, return_bridge,
)
from core.valuation_estimates import Estimate, PARAMETERS, PARAMETER_NAMES, estimate
from core.valuation_forecast import OperatingYear, projected_terminal
from core.valuation_margin import MarginStudy
from core.valuation_market import FUNDAMENTAL_SOURCE, FX_SOURCE, QUOTE_SOURCE, _chunks, _parallel, quote_session
from core.valuation_sensitivity import cash_differences
from core.valuation_risk import fetch_risk, risk_inputs, risk_windows


@dataclass(frozen=True)
class ScreenConfig:
    years: int = 5
    target: float = 0.08
    floor: float = 0.06
    growth: tuple[float | None, ...] = (0.04, 0.08, 0.0, -0.10)
    payout: float = 0.20
    cost: float = 0.10
    new_return: float = 0.12
    plans: dict[str, tuple[OperatingYear, ...]] | None = None
    starts: dict[str, float] | None = None
    flat_eps: dict[str, float | None] | None = None
    return_linked: bool = False
    joint_plan: tuple[OperatingYear, ...] | None = None
    alternate_plans: dict[str, tuple[OperatingYear, ...]] | None = None
    automatic_margin: bool = False
    growth_overrides: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.years, int) or not 1 <= self.years <= 20 or len(self.growth) != len(SCENARIOS):
            raise ValueError("筛选需四条情景、1 到 20 年持有期")
        for key, growth in zip(SCENARIOS, self.growth):
            if self.plans is not None and key == "repair" and growth is None:
                continue
            finite(growth, "预测期年均 EPS 增长率", minimum=-1, strict=True)
            if self.plans is not None and len(self.plans.get(key, ())) != self.years:
                raise ValueError("经营路径与持有年数不一致")
        finite(self.payout, "预测派息率", minimum=0, maximum=1)
        finite(self.target, "目标年化收益", minimum=-1, strict=True)
        finite(self.floor, "保守底线", minimum=-1, strict=True)
        Terminal(1.0, self.cost, self.new_return)

    def scale(self, start_eps, fx=None):
        if fx is not None:
            return 1 / finite(fx, "财报币 / 报价币汇率", minimum=0, strict=True)
        return start_eps / self.starts["base"] if self.starts else 1.0


@dataclass(frozen=True)
class IndependentConfig:
    years: int = 5
    target: float = 0.08
    floor: float = 0.06
    overrides: dict[str, float] = field(default_factory=dict)
    dividend_growth_cap: float | None = 0.01

    def __post_init__(self):
        if not isinstance(self.years, int) or not 1 <= self.years <= 20:
            raise ValueError("持有年数须为 1 到 20 年")
        finite(self.target, "目标年化收益", minimum=-1, strict=True)
        finite(self.floor, "保守底线", minimum=-1, strict=True)
        if self.dividend_growth_cap is not None:
            finite(self.dividend_growth_cap, "股息年增上限", minimum=0, maximum=1)
        for key, value in self.overrides.items():
            if key not in PARAMETERS:
                raise ValueError("未知覆盖项")
            low = -0.9 if key in SCENARIOS else 0 if key == "payout" else PERPETUAL_GROWTH
            finite(value, PARAMETER_NAMES[key], minimum=low, strict=low == PERPETUAL_GROWTH, maximum=1)

    def resolve(self, inputs, individual=None):
        overrides = {**self.overrides, **(individual or {})}
        missing = [PARAMETER_NAMES[k] for k in inputs.missing(overrides)]
        if missing:
            raise ValueError("缺少" + "、".join(missing))
        rates, plans = inputs.resolve(overrides)
        outlook = inputs.drivers.outlook
        joint = inputs.drivers.project(self.years, rates["payout"], overrides, scenarios=("stress",),
                                       joint=plans.get("stress")).get("stress")
        alternate = None
        if outlook.partial:
            anchors = {key: min((outlook.paths[key], outlook.alternate), key=lambda p: p.eps)
                       for key in ("base", "conservative")}
            alternate = inputs.drivers.project(self.years, rates["payout"], overrides, starts=anchors,
                                               scenarios=("base", "conservative"))
        return ScreenConfig(self.years, self.target, self.floor, tuple(rates.get(k) for k in SCENARIOS),
                            rates["payout"], rates["cost"], rates["new_return"], plans,
                            {key: point.eps for key, point in outlook.paths.items()},
                            {"flat": outlook.ttm.eps, "flat_normal": outlook.normal.eps if outlook.normal else None,
                             "flat_forecast": outlook.paths["base"].eps if outlook.partial and
                             outlook.paths["base"] is not outlook.ttm else None},
                            "new_return" not in overrides, joint, alternate, "conservative" not in overrides,
                            tuple(key for key in SCENARIOS if key in overrides))


def estimate_risk_group(market, currency, session, symbols, estimates, progress):
    """Fill CAPM inputs for one group, keeping its financial estimates on failure."""
    progress(0.0, f"{currency} 国债、市场风险溢价与基准周线")
    try:
        common = risk_inputs(market, currency, session)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        reason = "国债收益率或基准周线请求失败" if isinstance(exc, OSError) else str(exc)
        for code in symbols:
            estimates[code] = estimates[code].with_risk(reason, session)
        return reason
    done = 0
    for group in _chunks(list(symbols), 24):
        progress(done / len(symbols), f"周线与 Beta · {done}/{len(symbols)} 只")
        risks = _parallel(lambda code: fetch_risk(symbols[code], session, common), group)
        for code, risk in zip(group, risks):
            estimates[code] = estimates[code].with_risk(risk, session)
        done += len(group)
    return None


def estimate_universe(market, universe, quotes, reports, settings, load, progress, *, risk_failures=None):
    """Fetch only the selected, quoted non-financial companies. Isolate data failures."""
    session = quote_session(quotes)
    eligible = {}
    for member in universe.members:
        code = member.report_code
        report, quote = reports.get(code), quotes.get(member.code)
        if (report and quote and quote.time.date() == session and not report.financial and report.eps
                and report.eps > 0 and report.end <= session and (not report.announced or report.announced <= session)):
            eligible[code] = "hk" + code if market == "HK" else member.symbol
    estimates, warnings = {}, []
    batches = _chunks(sorted(eligible), 90 if market == "A" else 50)
    for i, codes in enumerate(batches):
        progress(0.55 * i / len(batches), f"财报、股本与估值样本 · 第 {i+1}/{len(batches)} 批")
        try:
            history = load(market, tuple((code, reports[code].currency) for code in codes), session)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            warnings.append(f"{market} 第 {i+1} 批历史财报不可用：{exc}")
            continue
        for code in codes:
            try:
                estimates[code] = estimate(history.get(code, ()), reports[code].end, session, settings.years,
                                           dividend_growth_cap=settings.dividend_growth_cap)
            except ValueError as exc:
                estimates[code] = str(exc)
    groups = {}
    for code, inputs in estimates.items():
        if isinstance(inputs, Estimate):
            groups.setdefault(reports[code].currency, {})[code] = eligible[code]
    count, total = 0, sum(map(len, groups.values()))
    for currency, symbols in groups.items():
        if "cost" in settings.overrides:
            for code in symbols:
                estimates[code] = estimates[code].with_risk("已全局指定 k，未取周线", session)
            continue

        def group_progress(fraction, text):
            progress(0.55 + 0.45 * (count + fraction * len(symbols)) / total, text)

        reason = estimate_risk_group(market, currency, session, symbols, estimates, group_progress)
        if reason:
            if risk_failures is None:
                warnings.append(f"{market} · {currency} 风险数据不可用：{reason}")
            else:
                risk_failures[market, currency] = symbols, reason
        count += len(symbols)
    return estimates, warnings


def _planned_paths(plans, scale, settings):
    paths, terminals = {}, {}
    for scenario, plan in plans.items():
        eps = tuple(y.eps * scale for y in plan)
        dividends = tuple(y.dividend * scale for y in plan)
        terminal = projected_terminal(eps[-1], settings.cost, settings.new_return, plan)
        paths[scenario], terminals[scenario] = Path(eps, dividends, terminal.value), terminal
    return paths, terminals


def projected_paths(start_eps, settings, *, fx=None):
    start_eps = finite(start_eps, "报价币起点 EPS", minimum=0, strict=True)
    if settings.plans:
        return _planned_paths(settings.plans, settings.scale(start_eps, fx), settings)
    paths, terminals = {}, {}
    for scenario, growth in zip(SCENARIOS, settings.growth):
        if growth is None:
            continue
        eps = tuple(start_eps * (1 + growth) ** year for year in range(1, settings.years + 1))
        dividends = tuple(e * settings.payout for e in eps)
        terminal = projected_terminal(eps[-1], settings.cost, settings.new_return)
        paths[scenario] = Path(eps, dividends, terminal.value)
        terminals[scenario] = terminal
    return paths, terminals


def window_checks(config, paths, risk):
    """Require all three distinct paired-return windows, not just the cheapest usable one."""
    missing = {"robust": float("nan"), "robust_target": float("nan"),
               "cost_stability": "资料不足", "cost_range": "—"}
    if not risk or len(risk.returns) <= 104:
        return missing
    windows = list(risk_windows(risk))
    # Require at least 90% coverage of nominal 3/2/1-year windows, in both time and observations.
    if any(n < weeks * .9 or not weeks * 6.3 <= (end - start).days <= weeks * 7.7
           for (n, start, end, *_), weeks in zip(windows, (156, 104, 52))):
        return missing
    costs = [row[-1] for row in windows]
    if len(costs) != 3 or any(k is None or not PERPETUAL_GROWTH < k < float("inf") for k in costs):
        return missing
    spread = round(max(costs) - min(costs), 12)
    stability = ("较稳定" if spread <= .01 else "一般" if spread <= .02 else
                 "较低" if spread <= .03 else "高度敏感")
    regular, uniform = [], []
    for k in costs:
        test = reprice(config, paths, k, return_at_cost(config, k), ("base", "conservative"))
        regular.append(dual_limit(test, config))
        uniform.append(uniform_limit(test, config))
    return {"robust": min(regular), "robust_target": min(uniform), "cost_stability": stability,
            "cost_range": f"{min(costs):.2%}～{max(costs):.2%}"}


def _applicability(price, paths, config, inputs, start_eps, fx, windows, flags):
    fixed = {}
    for pct in (6, 8, 10):
        k = pct / 100
        test = reprice(config, paths, k, return_at_cost(config, k), ("base", "conservative"))
        fixed[f"fixed_k_{pct}"] = dual_limit(test, config)
    fixed["window_k8"] = min(windows["robust"], fixed["fixed_k_8"])
    if config.cost < .05:
        flags.append("采用 k 低于 5%，核验长期风险依据")
    if inputs and inputs.risk:
        samples = list(risk_windows(inputs.risk))
        if len(samples) == 3 and all(c is not None and 0 < c < .06 for *_, c in samples):
            flags.append("三个 CAPM 窗口 k 均低于 6%")
        for n, _, _, beta, r2, _ in samples:
            if r2 is not None and r2 < .05:
                flags.append(f"{n} 周 R² 低于 5%，市场解释力弱")
            if beta is not None and beta < .3:
                flags.append(f"{n} 周 Beta 低于 0.3")
    anchor = config.starts["conservative"] * config.scale(start_eps, fx) if config.starts else start_eps
    bridge = return_bridge(price, anchor, paths["conservative"], config.floor)
    dependency = bridge["earnings_contribution"] < 0 and bridge["pe_change"] > .5
    if dependency:
        flags.append("保守盈利下降且退出 PE 扩张超过 50%")
    if not bridge["no_expansion_pass"] and paths["conservative"].value(config.floor) >= price:
        flags.append("保守收益达标依赖退出 PE 扩张")
    funding = "未核验"
    if inputs:
        flags.extend(inputs.blockers + inputs.quality_notes)
        peaks = [list(cash_differences(config.plans[k]))[-1][2] for k in ("base", "conservative")]
        funding = ("预测有缺口" if any(v and v > 1e-8 for v in peaks) else
                   "资料不足" if None in peaks else "预测未见缺口")
        if funding == "预测有缺口":
            flags.append("基准或保守累计现金为负，资金来源待核验")
    blocked = bool(inputs and inputs.blockers)
    return {**fixed, **bridge, "pe_dependency": dependency, "funding_check": funding,
            "data_eligible": not blocked, "data_status": ("财务口径待核验" if blocked else
                "未触发拦截" if inputs else "统一参数未查历史"),
            "quality_reason": "；".join(inputs.blockers) if inputs else "",
            "critical_share_gap": inputs.critical_share_gap if inputs else None}


def _screen_checks(price, threshold, comparisons, paths, config, inputs, start_eps, fx):
    passed = price <= threshold
    higher_k = config.cost + 0.005
    higher_limit = dual_limit(reprice(config, paths, higher_k, return_at_cost(config, higher_k),
                                     ("base", "conservative")), config)
    alternate = None
    joint_price = joint_total = None
    flags = []
    windows = window_checks(config, paths, inputs.risk if inputs else None)
    windows.update(margin_cap=float("nan"), margin_target=float("nan"), margin_robust=float("nan"),
                   margin_robust_target=float("nan"))
    if inputs and config.automatic_margin:
        study = MarginStudy(inputs.drivers, config, config.scale(start_eps, fx))
        capped = paths
        combined = windows
        if study.capped < study.original:
            plan = study.plan(study.capped)
            adjusted = replace(config, plans={**config.plans, "conservative": plan})
            changed, _ = _planned_paths({"conservative": plan}, study.scale, adjusted)
            capped = {**paths, **changed}
            combined = window_checks(adjusted, capped, inputs.risk)
        windows.update(margin_cap=dual_limit(capped, config), margin_target=uniform_limit(capped, config),
                       margin_robust=combined["robust"], margin_robust_target=combined["robust_target"])
    if inputs:
        losses = sum(p.margin is not None and p.margin < 0 and p.revenue > 0 for p in inputs.rolling)
        if losses:
            flags.append(f"历史 {losses} 期滚动亏损，正盈利估值未覆盖亏损恢复")
        if windows["cost_stability"] in ("较低", "高度敏感"):
            flags.append("资本成本窗口差异超过 2 个百分点")
        if config.plans["conservative"][-1].margin > config.plans["base"][-1].margin + 1e-10:
            flags.append("保守末年净利率高于基准，核对各情景起点")
    fragile = abs(price / threshold - 1) < 0.05
    if fragile:
        flags.append("报价距常规门槛不足 5%")
    if passed and price > windows["margin_cap"]:
        flags.append("保守净利率不高于基准时未通过")
        fragile = True
    if passed and price > uniform_limit(paths, config):
        flags.append("保守路径按目标收益折现后未通过")
        fragile = True
    if passed and price > windows["robust"]:
        flags.append("多窗口资本成本未通过")
        fragile = True
    if passed and price > higher_limit:
        flags.append("k 上调 0.5 个百分点后未通过")
        fragile = True
    if paths["stress"].exit_pe > paths["base"].exit_pe + 1e-8:
        flags.append("常规压力退出 PE 高于基准")
    if passed and price > comparisons["both_100"].limit:
        flags.append("常规通过但双零 λ 100% 未通过")
        fragile = True
    if inputs:
        flags.extend(inputs.drivers.outlook.flags)
        recent = inputs.periods[-24:]
        deviations = sum(p.share_gap is not None and abs(p.share_gap) > 0.03 for p in recent)
        low_confidence = sum(bool(p.share_basis) and not (p.verified_shares or p.capital_shares) for p in recent)
        if deviations:
            flags.append(f"{deviations} 期反推股数偏离采用股数超过 3%")
        if low_confidence:
            flags.append(f"{low_confidence} 期股数仅反推或待核验")
        if inputs.coverage[-1].cash is None:
            flags.append("TTM 现金缺项")
        elif inputs.coverage[-1].cash < 0:
            flags.append("TTM 扣资本付款后为负")
        if any(p[-1].shortfall for k, p in config.plans.items() if k in ("base", "conservative")):
            flags.append("退出资金缺口待核验")
        if (any(value is not None and value != 0 for p in recent for _, value in p.financial_cash)
                and inputs.coverage[-1].financial_net is None):
            flags.append("含金融业务现金流，未完成拆分")
        if config.alternate_plans:
            alternate_paths, _ = _planned_paths(config.alternate_plans, config.scale(start_eps, fx), config)
            alternate = dual_limit(alternate_paths, config)
            if passed and price > alternate:
                flags.append("较低盈利起点下未通过")
                fragile = True
        if joint := joint_stress(config, start_eps, fx):
            path, _ = joint
            joint_price = path.value(config.target)
            joint_total = (sum(path.dividends) + path.sale) / price - 1
    checks = _applicability(price, paths, config, inputs, start_eps, fx, windows, flags)
    status = ("财务口径待核验，仅原始试算" if not checks["data_eligible"] else
              "未通过常规门槛" if not passed else "临界通过，需人工复核" if fragile else
              "常规通过，数据需复核" if flags else "常规门槛通过")
    return {
        **checks, "effective_passed": passed and checks["data_eligible"] if inputs else None,
        **windows, "uniform_target": uniform_limit(paths, config), "regular_passed": passed, "status": status, "flags": "；".join(flags),
        "higher_k_threshold": higher_limit, "alternate_threshold": alternate, "joint_stress": joint_price,
        "joint_total": joint_total,
    }


def _fx(report_currency, quote_currency, quotes_fx):
    if not report_currency or not quote_currency:
        return None, None
    if report_currency == quote_currency:
        return 1.0, None
    given = [quotes_fx.get(currency) for currency in (report_currency, quote_currency) if currency != "CNY"]
    if not all(given):
        return None, None
    numer, denom = (quotes_fx[cur].cny_per_unit if cur != "CNY" else 1.0
                    for cur in (quote_currency, report_currency))
    return numer / denom, " / ".join(item.time.isoformat(timespec="seconds") for item in given)


def screen_universe(market, universe, quotes, reports, rates, settings, estimates=None, individual=None):
    candidates, skipped = [], []
    independent = isinstance(settings, IndependentConfig)
    session = quote_session(quotes)
    for member in universe.members:
        quote = quotes.get(member.code)
        report = reports.get(member.report_code)
        inputs = (estimates or {}).get(member.report_code)
        custom = (individual or {}).get((market, member.code), {})
        overrides = {**settings.overrides, **custom} if independent else {}
        detail = ""
        if quote is None or quote.time.date() != session:
            reason = "无有效报价、无成交或早于本市场最新交易日"
        elif report is None or report.end > session or (report.announced and report.announced > session):
            reason = "无可用年报 EPS"
        elif report.financial:
            reason = "金融类需单独模型"
        elif report.eps is None:
            reason = "年报 EPS 缺失"
        elif report.eps <= 0:
            reason = "年报 EPS 非正"
        elif market == "US" and report.currency != "USD":
            reason = "美股财报币或每股口径未核实"
        elif independent and not isinstance(inputs, Estimate):
            reason = "待核验：" + (inputs or "历史财报不可用")
        elif independent and (missing := inputs.missing(overrides)):
            reason = "待核验：" + "、".join(PARAMETER_NAMES[k] for k in missing)
            detail = "；".join(dict.fromkeys(inputs.reasons[k] for k in missing))
        else:
            fx, fx_time = _fx(report.currency, quote.currency, rates)
            if fx is None:
                reason = "报价币与财报币之间缺有效汇率"
            else:
                try:
                    config = settings.resolve(inputs, custom) if independent else settings
                    start_eps = (inputs.drivers.start.eps if independent else report.eps) / fx
                    paths, _ = projected_paths(start_eps, config, fx=fx)
                    prices = five_prices(paths, config.target, config.floor)
                    comparisons = comparison_paths(start_eps, config, paths, fx=fx)
                    checks = _screen_checks(quote.price, prices["dual"], comparisons, paths, config,
                                            inputs if independent else None, start_eps, fx)
                except ValueError as exc:
                    skipped.append({"市场": market, "代码": member.code, "名称": member.name,
                                    "原因": f"待核验：{exc}", "详情": ""})
                    continue
                gap = (quote.price - prices["dual"]) / prices["dual"]
                parameters = (*config.growth, config.payout, config.cost, config.new_return)
                candidates.append({
                    "market": market, "code": member.code, "name": member.name, "currency": quote.currency,
                    "price": quote.price, "threshold": prices["dual"], "gap": gap,
                    **{key: comparisons[key].limit if key in comparisons else float("nan")
                       for key in BENCHMARKS if key != "threshold"},
                    "base": prices["base"], "repair": prices["repair"], "stress": prices["stress"],
                    "start_eps": start_eps, "report_eps": report.eps, "report_currency": report.currency,
                    "report_basis": report.basis, "report_code": member.report_code, "report_end": report.end.isoformat(),
                    "report_notice": report.announced.isoformat() if report.announced else None,
                    "industry": report.industry, "fx": fx, "fx_time": fx_time,
                    "quote_time": quote.time.isoformat(timespec="seconds"), "quote_symbol": member.symbol,
                    "quote_source": QUOTE_SOURCE, "report_source": FUNDAMENTAL_SOURCE[market],
                    "fx_source": FX_SOURCE if fx_time else None,
                    "mode": "逐股估值" if independent else "统一参数",
                    "eps_end": (inputs.rolling[-1].end if independent else report.end).isoformat(),
                    "start_basis": (("隔离试算 · " if inputs.blockers else "") + inputs.drivers.start.basis
                                    if independent else "财报 EPS"),
                    **checks,
                    "overrides": "、".join(PARAMETER_NAMES[k] for k in overrides),
                    **{f"param_{key}": value for key, value in zip(PARAMETERS, parameters)},
                })
                continue
        skipped.append({"市场": market, "代码": member.code, "名称": member.name, "原因": reason, "详情": detail})
    return pd.DataFrame(candidates), pd.DataFrame(skipped), session


def filter_matches(stocks, tolerance, at_or_below=False, *, benchmark="threshold"):
    tolerance = finite(tolerance, "接近门槛范围", minimum=0)
    if stocks.empty:
        return stocks.copy()
    if "data_eligible" in stocks:
        stocks = stocks.loc[stocks["data_eligible"]]
    gap = stocks["gap"] if benchmark == "threshold" else relative_gap(stocks, benchmark)
    if at_or_below:
        include = gap.le(0)
    else:
        include = gap.abs().le(tolerance) | gap.abs().map(
            lambda distance: isclose(distance, tolerance, rel_tol=1e-12, abs_tol=1e-14)
        )
    return (stocks.loc[include].assign(distance=gap.loc[include].abs())
            .sort_values(["distance", "market", "code"]).drop(columns="distance").reset_index(drop=True))
