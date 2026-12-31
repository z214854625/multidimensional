"""Tables shared by the interactive valuation detail and its offline reports."""

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from core.stock_valuation import (
    PERPETUAL_GROWTH, Path, five_prices, fixed_multiple, holding_period_repair, per_share, present_value,
    required_eps_growth, reverse_price,
)
from core.valuation_comparison import (
    CONVERSIONS, benchmark_labels, screen_labels, comparison_paths, critical_cost, dual_limit, joint_stress, reprice,
    zero_growth_flows, zero_growth_sale,
)
from core.valuation_estimates import PARAMETERS, PARAMETER_NAMES
from core.valuation_forecast import linked_return_for_sale, projected_terminal, transition_budget
from core.valuation_sensitivity import cash_differences, policy_paths, price_plan
from core.valuation_margin import MarginStudy, latest_margin
from core.valuation_risk import COUNTRIES, ERP_SOURCE, HKMA, risk_windows


SCENARIO_LABELS = {"base": "基准", "repair": "持续修复", "conservative": "保守", "stress": "压力"}
SCREEN_LABELS = {
    "base": "初筛基准", "repair": "初筛修复", "dual": "初筛门槛", "stress": "初筛压力", "combined": "初筛综合",
}


@dataclass(frozen=True)
class Rate:
    """Keep the unrounded fraction until a display or export format is chosen."""
    value: float | None
    digits: int = 2


@dataclass(frozen=True)
class Section:
    title: str
    tables: tuple[list[dict], ...]
    notes: tuple[str, ...] = ()
    links: tuple[tuple[str, str], ...] = ()


def amount(value):
    return "—" if value is None or not isfinite(value) else f"{value:,.6f}".rstrip("0").rstrip(".")


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def display(value):
    if isinstance(value, Rate):
        return "—" if value.value is None or not isfinite(value.value) else f"{value.value:.{value.digits}%}"
    if isinstance(value, float):
        return amount(value)
    if isinstance(value, bool):
        return "是" if value else "否"
    return "—" if value is None or value == "" else str(value)


def audit_rows(items):
    return [{"项目": label, "数值": value, "口径或来源": basis} for label, value, basis in items]


def parameter_values(config):
    return dict(zip(PARAMETERS, (*config.growth, config.payout, config.cost, config.new_return)))


def start_section(inputs):
    outlook, latest = inputs.drivers.outlook, inputs.periods[-1]
    ttm = outlook.ttm
    prior_sales, prior_profit = (outlook.seasons[0][1:3] if outlook.seasons and
                                outlook.seasons[0][0].year == ttm.year - 1 else (None, None))
    rows = []

    def add(label, sales, profit, shares, completion=False):
        eps = profit / shares if shares else None
        remaining_sales = sales - latest.revenue if completion else None
        remaining_profit = profit - latest.recurring if completion else None
        rows.append({"项目": label, "营收": sales, "估值利润": profit, "股数": shares, "EPS": eps,
                     "相对 TTM": Rate(eps / ttm.eps - 1 if eps is not None else None),
                     "剩余营收": remaining_sales, "剩余利润": remaining_profit,
                     "剩余营收同比": Rate(remaining_sales / prior_sales - 1 if completion and prior_sales else None),
                     "剩余利润同比": Rate(remaining_profit / prior_profit - 1 if completion and
                                        prior_profit is not None and prior_profit > 0 else None)})

    add(ttm.basis, ttm.revenue, ttm.profit, ttm.shares)
    normal = outlook.normal
    if normal:
        add(normal.basis, normal.revenue, normal.profit, normal.shares)
    else:
        add("正常化代理：至少三个完整年度且中位数利润率为正，未满足", None, None, None)
    notes = []
    if outlook.partial:
        add(f"已披露至 {latest.end}", latest.revenue, latest.recurring, None)
        for point in outlook.forecasts:
            add(point.basis, point.revenue, point.profit, point.shares, completion=True)
        if outlook.flat_profit is not None:
            add("环比持平诊断：未披露各季利润与最近单季相同", None, outlook.flat_profit, latest.shares)
        notes.extend((
            "各方法保留本年已披露累计值。季节性法以同期剩余/累计营收比中位数补收入，净利率取历史中位数与"
            "本年累计的较低值，仅作诊断。基准默认延续累计同比，其次上年剩余期间持平、已实现 TTM；"
            "有具名人工经营预测时优先采用。保守取基准与同比持平中 EPS 较低者，"
            "压力同时参考较弱的累计和最近单季同比。保留整套收入和利润，不混搭最高值。",
            "环比持平仅诊断低基数退出，不计入预测。全年补全以最新累计股数近似，"
            "从下一完整财年起逐年估算，按整年年末折现，未作不足一年的时间调整。",
        ))
    for key in ("base", "conservative", "stress"):
        p = outlook.paths[key]
        add(f"{SCENARIO_LABELS[key]}计价 · {p.basis}", p.revenue, p.profit, p.shares, p in outlook.forecasts)
    if outlook.partial:
        p = outlook.alternate
        add(f"较低起点测试 · {p.basis}", p.revenue, p.profit, p.shares, p in outlook.forecasts)
    notes.extend(outlook.flags)
    seasons = [{"参照财年": end, "剩余收入": sales, "剩余利润": profit,
                "剩余/累计收入": Rate(ratio), "剩余净利率": Rate(profit / sales)}
               for end, sales, profit, ratio in outlook.seasons]
    return Section("盈利起点与低基数退出", (rows, seasons) if seasons else (rows,), tuple(notes))


def estimate_sections(inputs, overrides, individual, market, currency):
    values, _ = inputs.resolve({**overrides, **individual})
    rows = []
    for key in PARAMETERS:
        mean, median, count = inputs.statistics(key)
        if key not in values:
            source = "不适用" if key == "repair" and "payout" in values else "待核验"
        elif key in individual or key in overrides:
            source = "个股覆盖" if key in individual else "批量覆盖"
        else:
            source = {"cost": "CAPM", "new_return": "无超额回报假设", "payout": "历史估算"}.get(key, "逐年推演")
        rows.append({
            "参数": PARAMETER_NAMES[key], "最终采用": Rate(values.get(key)), "来源": source,
            "自动估算": Rate(inputs.values.get(key)), "批量覆盖": Rate(overrides.get(key)),
            "个股覆盖": Rate(individual.get(key)), "历史均值": Rate(mean), "中位数": Rate(median),
            "样本数": len(inputs.risk.returns) if key == "cost" and inputs.risk else count,
            "计算依据": inputs.reasons[key],
        })
    basis = "扣非归母利润、基本 EPS" if market == "A" else "归母利润、优先摊薄 EPS"
    notes = ["自动 EPS 年增为逐年路径折算的复合增速；人工指定则固定逐年增长。派息率为计划比例，非实付承诺。",
             *inputs.notes, f"东方财富 · {basis} · 金额单位 {currency} · 初筛使用历史代理值，未验证未来项目及稳定期。"]
    if "repair" not in values and "payout" in values:
        notes.append("修复价不适用：无独立利润率修复依据或与基准路径重复。")
    if market == "HK":
        notes.append("港股指标源没有公告日，报告期与报表币已匹配，披露时点仍待核验。")
    yield Section("参数推导", (rows,), tuple(notes))
    yield start_section(inputs)

    rolling = [{
        "报告期": p.end, "TTM 营收": p.revenue, "TTM 归母": p.net, "TTM 盈利": p.profit, "估值利润同比": Rate(p.profit_growth), "滚动股数": p.shares,
        "TTM EPS": p.eps, "净利率": Rate(p.margin), "EPS 同比": Rate(p.growth),
        "营收同比": Rate(p.sales_growth), "每股营收同比": Rate(p.unit_sales_growth), "EPS 同比剔除原因": p.excluded,
    } for p in reversed(inputs.rolling)]
    periods = [{
        "财报截止": p.end, "公告日": p.announced, "接口更新日": p.updated, "财季": p.quarter, "累计营收": p.revenue,
        "累计归母": p.net, "累计估值利润": p.recurring, "接口 EPS": p.eps, "接口扣非 EPS": p.recurring_eps,
        "同股本估值 EPS": p.recurring / p.shares if p.shares and p.recurring is not None else None,
        "股数来源": ("人工核实" if p.verified_shares else "同期股本估算" if p.capital_shares else
                    "利润反推" if p.shares else "不可核验"),
        "同口径反推股数": p.implied_shares, "反推补调倍数": p.share_factor, "核实加权股数": p.verified_shares,
        "同期股本估计": p.capital_shares, "采用股数": p.shares, "反推偏差": Rate(p.share_gap),
        "经营现金净额": p.operating, "资本付款": p.capex, "净借款": p.borrowing,
        "ROE (%)": p.roe, "ROIC (%)": p.roic,
        "股数依据": ("核实：" + p.share_source if p.verified_shares is not None else
                  p.share_basis or "归母利润 / EPS（估，拆并股口径待核验）"),
    } for p in reversed(inputs.periods)]
    margins = [p.margin for p in inputs.rolling if (p.revenue or 0) > 0 and p.margin is not None]
    samples = []
    for label, values in (("全部有效", margins), ("仅正利润率", [v for v in margins if v > 0])):
        if values:
            losses = sum(v < 0 for v in values)
            samples.append({"滚动净利率": label, "期数": len(values), "亏损期数": losses,
                            "亏损占比": Rate(losses / len(values)), "最低": Rate(min(values)),
                            **{f"P{q}": Rate(float(np.percentile(values, q))) for q in (10, 25, 50, 75)}})
    if samples:
        note = "重叠 TTM 不是独立季度；原估值仍使用正利润率样本。"
        if samples[0]["P10"].value <= 0:
            note += "全部样本 P10 非正，压力估值不能代表亏损期，须另核验恢复及融资。"
        yield Section("历史净利率与亏损风险", (samples,), (note,))
    yield Section("滚动盈利、分位数与季度财报", (rolling, periods), (
        "TTM = 本期累计 + 上年全年 − 上年同期。股数优先使用人工核实的财报加权股数，"
        "其次是 A 股同期稳定总股本或按可核实变动日加权；更弱证据才用利润 / EPS 反推。"
        "加权按报告覆盖天数，缺年界才用季度数。TTM EPS = 滚动盈利 / 滚动股数。",
        "送转按实施日统一股本单位；仅在判断反推数是否已追溯时使用 3% 误差容限。"
        "变动日期、库存股或拆分比例不能核实时不冒充已核实股数。反推偏差相对采用股数。",
    ))
    annual = [p for p in reversed(inputs.periods) if p.quarter == 4]
    dividends = [{
        "财年": p.end, "纳入": p in inputs.years, "归母利润": p.net, "估值利润": p.recurring,
        "分红金额": p.paid, "每股分红（同股本）": p.dps,
        "估值口径派息率": Rate(p.paid / p.recurring if p.recurring and p.recurring > 0 and p.paid is not None else None),
        "法定口径派息率": Rate(p.paid / p.net if p.net and p.net > 0 and p.paid is not None else None),
        "经营现金净额": p.operating, "资本开支": p.capex, "派息依据": p.dividend_basis or "未核实",
    } for p in annual]
    dividend_note = (
        "东方财富分红送配 · 按归属财年合计已实施的每十股税前派现 × 披露总股本 / 10。"
        "剔除明确标注的特别分红；总股本与实际享息股数可能不同，未披露不按零计。" if market == "A" else
        "东方财富年度现金流量表 · 支付年度口径，可能包含特别股息或少数股东分红。"
    )
    coverage = [{
        "区间": c.window, "经营现金净额": c.operating, "资本付款": c.capex, "扣除资本付款后": c.cash,
        "净借款": c.borrowing, "估值利润": c.profit, "同期分红": c.paid, "覆盖率": Rate(c.ratio),
        "判断": ("缺现金流数据" if c.cash is None else "现金为负" if c.cash < 0 else
               "未核实分红" if c.paid is None else "无派息" if c.paid == 0 else
               "覆盖不足" if c.ratio < 1 else "覆盖"),
    } for c in inputs.coverage]
    yield Section("历史分红与现金覆盖", (dividends, coverage), (dividend_note,
        "覆盖率 = (经营现金净额 − 资本付款) / 同期现金分红，不是完整 FCFE。净借款单列，不用于支持分红。"
        "累计及 TTM 不混用财年分红；缺项留空。"))
    scopes = [{
        "区间": w.window, "合并经营现金": w.operating, "合并净利润": w.consolidated_profit,
        "少数股东损益": w.minority_profit, "可辨金融净流入": w.financial_net,
        "投影用经营现金代理": w.adjusted_operating, "历史营运资金增加": w.working_capital,
        "经营现金 / 合并净利润": Rate(w.operating / w.consolidated_profit if w.operating is not None and
                                     w.consolidated_profit is not None and w.consolidated_profit > 0 else None),
        "旧口径 经营现金 / 估值利润": Rate(w.operating / w.profit if w.operating is not None and
                                        w.profit is not None and w.profit > 0 else None),
    } for w in inputs.coverage]
    finance = [{
        "报告期": p.end, **dict(p.financial_cash),
    } for p in reversed(inputs.periods[-24:]) if any(value is not None for _, value in p.financial_cash)]
    yield Section("经营现金流口径与金融业务", (scopes, finance) if finance else (scopes,), (
        "现金流和资本付款仍是合并口径。分列合并利润、少数股东利润和估值利润，利润差额不等于真实少数股东现金流。"
        "金融项目列保留接口字段名，按流入为正、流出为负展示。只在各项齐备时合计并扣除净流入，"
        "缺项不填零；未完成金融分部和股东现金对账时，仍为受限代理。历史营运资金变化已计入经营现金，不再重复扣减。",
    ))
    pairs = [{
        "利润兑现年": i.end, "利润增量": i.increase, "上年现金净投入": i.cash, "上年权益增量": i.equity,
        "增量回报": Rate(i.rate), "不扣净借款的投入": i.before_borrowing,
        "融资敏感性对照": Rate(i.increase / i.before_borrowing if i.rate is not None and
                            i.before_borrowing and i.before_borrowing > 0 else None), "剔除原因": i.excluded,
    } for i in reversed(inputs.investments)]
    investments = [{
        "财年": p.end, "估值利润": p.recurring, "归母权益": p.equity, "并购支出": p.acquisitions,
        "资本开支": p.capex, "折旧摊销": p.depreciation, "营运资金增量": p.working_capital,
        "净借款": p.borrowing, "ROE (%)": p.roe, "ROIC (%)": p.roic,
    } for p in annual]
    yield Section("历史增量回报 · 逐年配对", (pairs, investments), (
        inputs.reasons["new_return"] + "。现金净投入 = 资本开支 − 折旧摊销 + 营运资金增量 − 净借款。"
        "融资敏感性对照仅将净借款从投入公式中移除，非替代回报率。"
        "合并现金流与归母利润口径可能不同，未完全分离周期、少数股东及并购影响，不是项目实际回报率。",
    ))
    if inputs.risk:
        r = inputs.risk
        risk = audit_rows([
            ("10 年国债", Rate(r.rate, 4), f"{currency} · {r.rate_date} · " +
             ("香港金管局月末" if currency == "HKD" else "东方财富中美国债收益率")),
            ("市场风险溢价", Rate(r.premium), f"Damodaran · {COUNTRIES[market]} · {r.premium_date}"),
            ("Beta", r.beta, f"{r.symbol} · {r.basis} · {r.benchmark} · {len(r.returns)} 周"),
            ("k 估计", Rate(r.cost, 6), "同币种国债收益率 + Beta × 市场风险溢价"),
        ])
        weeks = [{"期初": start, "期末": end, "个股收益": Rate(stock, 8), "指数收益": Rate(index, 8)}
                 for start, end, stock, index in reversed(r.returns)]
        windows = [{"样本周数": n, "起日": start, "止日": end, "Beta": beta, "R²": Rate(r2), "k": Rate(cost)}
                   for n, start, end, beta, r2, cost in risk_windows(r)]
        yield Section("股权资本成本 k · CAPM 与周收益", (risk, windows, weeks), (
            "Beta = 个股与指数周收益协方差 / 指数周收益方差；近三年已结束周，同日配对，"
            "剔除跨度不在 3 至 11 天内或个股涨跌幅超过 50% 的样本。",
            "R² 为个股与基准周收益相关系数的平方。默认采用完整窗口；短窗口只作敏感性诊断。",
        ), (("风险溢价来源", ERP_SOURCE), ("国债收益率来源", HKMA if currency == "HKD" else
                                    "https://data.eastmoney.com/cjsj/zmgzsyl.html")))


def input_section(stock, catalog, catalog_date, inputs):
    rows = audit_rows([
        ("行情价格", stock["price"], f"{stock['quote_source']} · {stock['quote_time']} · 不复权"),
        ("财报 EPS", stock["report_eps"],
         f"{stock['report_currency']} · {stock['report_source']} · {stock['report_basis']} · 证券 {stock['report_code']}"),
        ("财报期间 / 公告日", f"{stock['report_end']} / {stock['report_notice'] or '来源未提供'}", "完整财年"),
        ("财报币 / 报价币", stock["fx"], f"{stock['fx_source']} · {stock['fx_time']}" if stock["fx_time"] else "同币种"),
        ("报价币起点 EPS", stock["start_eps"],
         f"{inputs.drivers.start.basis} EPS {amount(inputs.drivers.start.eps)} / 汇率" if inputs else "财报 EPS / 汇率"),
        ("成分名单日期", catalog_date, catalog),
    ])
    if stock["market"] == "A":
        url = "https://emweb.securities.eastmoney.com/PC_HSF10/NewFinanceAnalysis/Index?type=web&code=" + stock["quote_symbol"].upper()
    elif stock["market"] == "HK":
        url = "https://emweb.securities.eastmoney.com/PC_HKF10/NewFinancialAnalysis/index?type=web&code=" + stock["report_code"]
    else:
        url = "https://emweb.eastmoney.com/PC_USF10/pages/index.html?type=web&code=" + stock["report_code"] + "#/cwfx"
    return Section("输入核对", (rows,), links=(
        ("打开行情来源", f"https://qt.gtimg.cn/q={stock['quote_symbol']}"), ("打开财报来源", url),
    ))


def operating_section(config, inputs, currency):
    d = inputs.drivers
    rows, post, bridge = [], [], []
    recent = latest_margin(inputs.periods)
    current = inputs.periods[-1]
    for key, plan in config.plans.items():
        start = d.outlook.paths[key]
        sales = start.revenue / start.shares
        remaining = None
        if d.outlook.partial and start is not d.outlook.ttm and start.revenue > current.revenue:
            remaining = (start.profit - current.recurring) / (start.revenue - current.revenue)
        first = plan[0].margin
        bridge.append({"经营路径": SCENARIO_LABELS[key], "最近实际单季": Rate(recent),
                       "剩余期间估计": Rate(remaining), "首年净利率": Rate(first),
                       "较单季（百分点）": (first - recent) * 100 if recent is not None else None,
                       "较剩余期间（百分点）": (first - remaining) * 100 if remaining is not None else None})
        for n, (y, (net, total, peak)) in enumerate(zip(plan, cash_differences(plan)), 1):
            rows.append({
                "情景": SCENARIO_LABELS[key], "财年": start.year + n, "收入增长": Rate(y.sales / sales - 1),
                "营收": y.sales * start.shares, "净利率": Rate(y.margin), "估值利润": y.eps * start.shares,
                "EPS": y.eps, "EPS 增速": Rate(y.growth), "扩张权益需求/股": y.investment,
                "经营现金/股": y.operating, "营运资金占用/股": y.working_capital,
                "资本付款/股": y.capex, "扣资本付款后/股": y.available,
                "待弥补缺口/股": y.shortfall, "计划股息/股": y.planned, "实付估计/股": y.dividend,
                "实付比例": Rate(y.dividend / y.eps), "实付后留存/股": y.retained,
                "扣扩张需求后未计价留存/股": y.unused_retained,
                "扣资本付款及分红后现金差额/股": net, "累计分红后现金差额/股": total,
                "截至当年最大累计现金缺口/股": peak,
            })
            sales = y.sales
        for n, (eps, b, flow) in enumerate(transition_budget(plan[-1], config.new_return), 1):
            post.append({"情景": SCENARIO_LABELS[key], "过渡财年": start.year + config.years + n, "EPS": eps,
                         "再投资率": Rate(b), "净投入/股": eps * b, "过渡 FCFE/股": flow})
    notes = [
        f"财报币 {currency}，各情景以其起点股数固定。自动收入需求向常规 1% 逐年收敛（第 6 年到达），"
        "并受上年实际留存 / 上年收入 / 权益强度约束。首年留存以起点盈利、历史股息与现金上限近似。"
        f"权益强度为近五年平均权益/营收的中位数 {amount(d.intensity)}。净利率五年线性过渡；"
        "人工 EPS 增速则按起点利润率反推所需收入。",
        f"经营现金转化代理、资本付款/收入从 TTM 的 {percent(d.current_conversion)}、{percent(d.current_capex)}"
        f"逐年过渡至历史中位数 {percent(d.normal_conversion)}、{percent(d.normal_capex)}。压力资本付款不低于实际 TTM 每股额。",
        ("营运资金数据齐备：从扣营运资金前的现金比率预测，再扣按收入估算的营运资金占用，不预计资金释放。"
         if d.working else "缺完整的营运资金对账，经营现金使用已含营运资金变动的代理，不另扣或按零填入。"),
        "扩张权益需求 = 正收入增量 × 权益强度。资金上限取利润减扩张需求、经营现金减资本付款两者较低值，"
        "先弥补预测期内往年缺口，不重复扣减投入，不预支借款。未落实融资、利息和稀释，资金缺口须独立核验。",
        f"实付取计划、资金上限、历史现金上限（近 5/3/2 年调整经营现金扣资本付款/估值利润的最低非负限额 "
        f"{percent(d.cash_limit)}）的较低值，最低为零。"
        + (f"每股股息另限 {amount(d.last_dps)} 按 {percent(d.dividend_growth_cap)} 年增（含人工派息率）。"
           if d.last_dps is not None and d.dividend_growth_cap is not None else "未启用每股股息上限或缺历史股息。")
        + "实付后留存扣扩张需求单列，"
        "不视为已到账资金，也不加回退出价值。",
        "退出后两年仅作过渡假设，EPS 按 1% 增长。由退出年扩张需求/利润和 1 − 扣资本付款后现金/利润"
        "的较大者（限 0 至 100%）分三步过渡到 g/R；无权益强度时用留存率代理。过渡现金流只折入卖价。",
    ]
    gaps = [SCENARIO_LABELS[k] for k, plan in config.plans.items() if plan[-1].shortfall]
    if gaps:
        notes.insert(0, f"退出时仍有资金缺口：{'、'.join(gaps)}。未假定债务已落实，价格仅作条件测试。")
    notes.append("现金差额从零累计，只扣资本付款和实付股息，未纳入期初资金、融资、偿债及回购。"
                 "不等于可用余额或权益扩张缺口，不加回终值。剩余期间为预测，不一定是单季。")
    return Section("逐年经营、资金约束与过渡期", (rows, post, bridge), tuple(notes))


def comparison_sections(stock, config, paths, terminals):
    start, price = stock["start_eps"], stock["price"]
    comparisons = comparison_paths(start, config, paths, fx=stock.get("fx"))
    labels = benchmark_labels(config.plans is not None)
    regular = comparisons["threshold"].limit
    rows, breakdown = [], []
    for key, test in comparisons.items():
        stress = test.paths.get("stress")
        rows.append({
            "估值对照": labels[key], "筛选价": test.limit, "报价偏离": Rate((price - test.limit) / test.limit),
            "目标折现价": test.base_price, "底线折现价": test.floor_price,
            "压力价": stress.value(config.target) if stress else None,
            "较常规门槛": Rate(test.limit / regular - 1),
        })
        for scenario, path in test.paths.items():
            flat = "conservative" not in test.paths
            rate = config.floor if scenario == "conservative" else config.target
            if test.conversion is None:
                terminal = terminals[scenario]
                growth, reinvestment = PERPETUAL_GROWTH, terminal.reinvestment_rate
                flows, fcfe = terminal.transition, terminal.first_fcfe
                new_return = Rate(config.new_return)
            else:
                plan = config.plans[scenario] if config.plans and not flat else None
                growth, reinvestment = 0.0, 0.0
                flows = zero_growth_flows(path.eps[-1], test.conversion, plan)
                fcfe = path.eps[-1] * test.conversion
                new_return = "不适用"
            breakdown.append({
                "估值对照": labels[key], "经营情景": "EPS 持平" if flat else SCENARIO_LABELS[scenario],
                "折现率": Rate(rate), "股息现值": present_value(path.dividends, rate),
                "末年 EPS": path.eps[-1], "g": Rate(growth), "k": Rate(config.cost, 4), "稳定期 R": new_return,
                "增长再投资率": Rate(reinvestment),
                "稳定现金转化率": Rate(1 - reinvestment if test.conversion is None else test.conversion),
                "过渡期 FCFE 1": flows[0] if flows else None, "过渡期 FCFE 2": flows[1] if flows else None,
                "过渡期现值": present_value(flows, config.cost), "首个稳定年 FCFE": fcfe,
                "退出 PE": path.exit_pe, "卖价": path.sale, "卖价现值": path.sale / (1 + rate) ** config.years,
                "条件价格": path.value(rate), "报价买入 IRR": Rate(path.returns(price)["irr"]),
            })
    notes = [
        f"除零增长参考价外，筛选价取基准按 {percent(config.target)}、保守按 {percent(config.floor)} 折现的较低价。"
        "压力价沿用压力 EPS 路径，按目标折现。报价偏离 = (报价 − 筛选价) / 筛选价。",
        "仅永续增长归零按 λ = 100% 测试。双零指永续增长和持有期分红贡献均为零。"
        "不改变经营预算、计划派息和原有 EPS，不把忽略的股息加回卖价，不计额外修复、资产或溢价。",
        ("零增长分别固定为已实现 TTM、正常化代理或全年补全 EPS，缺少起点的对照不出价。"
         if config.plans else f"统一模式零增长以年报 EPS {amount(start)} 为起点。")
        + "退出即稳定，只用目标折现价筛选。零增长不是价格底部，也不替代负增长压力测试。",
    ]
    if all(not any(path.dividends) for path in comparisons["threshold"].paths.values()):
        notes.insert(0, "基准、保守、压力路径的持有期股息本已为零，因此仅分红贡献归零与常规相同，"
                     "双零 λ 100% 与仅永续增长归零相同。")
    yield Section(f"归零对照（每股 {stock['currency']}）", (rows,), tuple(notes))
    transition = ("逐股模式保留两年过渡，退出后 EPS 持平，资金占用比例从退出年分三步过渡至 1 − λ。"
                  "卖价 = 过渡期 FCFE 现值 + 末年 EPS × λ / k / (1 + k)²。"
                  if config.plans else "统一参数模式退出即稳定，无过渡期。")
    yield Section("归零对照 · 现金流与退出估值", (breakdown,), (
        "仅分红贡献归零保留常规卖价。g = 0 时增长再投资率为 0，R 不适用。"
        "λ = 稳定期可持续 FCFE / 正常化盈利，各档均为假设，不代表已核实维护性资本开支、营运资金或偿债需求。",
        "对仅永续增长归零和双零：" + transition + "退出即稳定时，卖价 = 末年 EPS × λ / k。"
        "条件价格 = 股息现值 + 卖价 / (1 + 折现率)^持有年数。",
    ))
    yield _zero_sensitivity(stock, config, paths)


def _zero_sensitivity(stock, config, paths):
    start, price = stock["start_eps"], stock["price"]
    if config.flat_eps:
        start = config.flat_eps["flat"] * config.scale(start, stock.get("fx"))
    years, target, floor = config.years, config.target, config.floor
    growth_rows, risk_rows = [], []
    for growth in (-0.10, -0.05, 0, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25):
        eps = start * (1 + growth) ** years
        growth_rows.append({
            "EPS 恒定年增": Rate(growth), "末年 EPS": eps,
            **{f"λ {c:.0%}": zero_growth_sale(eps, config.cost, c) / (1 + target) ** years for c in CONVERSIONS},
        })
    zeros = (0.0,) * years
    for cost in (config.cost, config.cost + 0.005, config.cost + 0.01):
        for conversion in CONVERSIONS:
            multiple = conversion / cost
            sale = zero_growth_sale(start, cost, conversion)
            base = paths["base"].eps[-1] * multiple / (1 + target) ** years
            conservative = paths["conservative"].eps[-1] * multiple / (1 + floor) ** years
            risk_rows.append({
                "k": Rate(cost, 4), "λ": Rate(conversion), "起点 EPS": start, "退出 PE": multiple, "零增长卖价": sale,
                "零增长目标价": sale / (1 + target) ** years, "零增长底线价": sale / (1 + floor) ** years,
                "双零基准价": base, "双零门槛": min(base, conservative),
                "双零压力价": paths["stress"].eps[-1] * multiple / (1 + target) ** years,
                "目标所需 EPS 复合增速": Rate(required_eps_growth(start, price, target, zeros, multiple)),
                "底线所需 EPS 复合增速": Rate(required_eps_growth(start, price, floor, zeros, multiple)),
            })
    return Section("退出即稳定 · EPS 增长、现金转化率与资本成本", (growth_rows, risk_rows), (
        "单独测试退出即稳定，不含过渡期。g 和持有期股息贡献均为 0，退出 PE = λ / k。"
        f"首表以当前 k 按目标 {percent(target)} 折现；次表另将 k 上调 0.5 和 1 个百分点。",
        "零增长价 = 起点 EPS × λ / k / (1 + 折现率)^持有年数；逐股模式用已实现 TTM。双零沿用各情景末年 EPS。"
        "按现价反推所需恒定 EPS 增速，不是盈利预测。",
    ))


def screening_section(stock, config, paths, benchmark):
    price = stock["price"]
    labels = screen_labels(config.plans is not None)
    critical, critical_status = critical_cost(price, config, paths)
    items = []
    for title, limit, basis in (
        ("常规双门槛", stock["threshold"], "基准目标与保守底线取低者"),
        (f"当前筛选依据 · {labels[benchmark]}", stock[benchmark], "接近门槛可包含门槛上方股票"),
        (labels["uniform_target"], stock["uniform_target"], "基准和保守均按目标收益折现，取低者"),
        *((labels[key], stock[key], "完整、104、52 周三个不同有效窗口取低；" +
           ("R 随 k" if config.return_linked else "R 固定")) for key in ("robust", "robust_target") if key in labels),
        *((labels[key], stock[key], "保守末年净利率不高于基准，重算经营路径；人工保守增速不适用")
          for key in ("margin_cap", "margin_target", "margin_robust", "margin_robust_target") if key in labels),
        *((labels[key], stock[key], "独立 k 压力对照，非资本成本下限；" + ("R 随 k" if config.return_linked else "R 固定"))
          for key in ("fixed_k_6", "fixed_k_8", "fixed_k_10", "window_k8") if key in labels),
        ("资本成本敏感性", stock["higher_k_threshold"],
         "k 上调 0.5 个百分点；" + ("R 同步等于 k" if config.return_linked else "R 固定")),
        ("盈利起点稳健性", stock["alternate_threshold"], "较低盈利起点下，完整重算基准和保守经营路径"),
        ("双零保守门槛", stock["both_100"], "g 和持有期分红贡献均为零，λ 100% 条件测试"),
    ):
        available = limit is not None and isfinite(limit)
        judgment = ("通过" if price <= limit else "未通过") if available else "不适用或资料不足"
        if not stock["data_eligible"] and available:
            judgment = "隔离试算 · " + judgment
        items.append({"筛选核验": title, "条件价格": limit, "判断": judgment, "口径": basis})
    conservative = paths["conservative"]
    irr = conservative.returns(price)["irr"]
    facts = audit_rows([
        ("财务资格", stock["data_status"], stock["quality_reason"] or "仅内部检查，未核验原始公告"),
        ("关键股数最大偏差", Rate(stock["critical_share_gap"]), "与采用股数比较；含已人工核实的差异"),
        ("基准及保守资金", stock["funding_check"], "仅预测期累计现金，不含期初资金和融资"),
        ("稳定盈利资本化倍数", (1 - PERPETUAL_GROWTH / config.new_return) / (config.cost - PERPETUAL_GROWTH),
         "(1−g/R)/(k−g)，不含退出后过渡；R=k 时为 1/k"),
        ("综合筛选状态", stock["status"], "只判定常规门槛及相关预警，不把接近门槛当作通过"),
        ("保守统一目标估值", conservative.value(config.target), "只改变持有期折现率"),
        ("保守现价 IRR", Rate(irr), "含逐年实付股息"),
        ("保守收益余量 (bp)", (irr - config.floor) * 10000 if irr is not None else None, "相对保守底线"),
        ("资本成本稳定性", stock["cost_stability"], f"窗口 k：{stock['cost_range']}；极差按 1、2、3 个百分点分级，非置信区间"),
        ("临界资本成本 k", Rate(critical, 6), critical_status),
        ("资本成本余量 (bp)", (critical - config.cost) * 10000 if critical is not None else None, "临界 k − 最终 k"),
        ("k 变动余量", Rate(critical - config.cost if critical is not None else None, 6),
         "临界 k − 最终 k；单位为比例，负值表示须降低 k 才能达标"),
        ("预警", stock["flags"] or "未触发所列规则", "初筛规则，非买入判断"),
    ])
    hurdles = []
    for name, rate in (("保守底线", config.floor), ("统一目标", config.target)):
        sale = max(0, price - present_value(conservative.dividends, rate)) * (1 + rate) ** config.years
        required = sale / conservative.eps[-1]
        hurdles.append({"保守路径": name, "收益要求": Rate(rate), "临界退出 PE": required,
                        "模型退出 PE": conservative.exit_pe, "退出 PE 余量": conservative.exit_pe - required})
    failed = [row["筛选核验"] for row in items[2:] if row["判断"] == "未通过"]
    notes = ("常规通过，但以下对照未通过：" + "、".join(failed),) if failed and price <= stock["threshold"] else ()
    bridge = audit_rows([
        ("保守起点 PE", stock["initial_pe"], "报价 / 保守起点 EPS"),
        ("保守退出 PE", stock["exit_pe"], "除息卖价 / 末年 EPS"),
        ("PE 累计变化", Rate(stock["pe_change"]), "退出 PE / 起点 PE − 1，不直接与盈利涨幅相加"),
        ("盈利贡献", Rate(stock["earnings_contribution"]), "先保持起点 PE 不变"),
        ("估值倍数贡献", Rate(stock["pe_contribution"]), "含盈利与 PE 的交互项"),
        ("股息贡献", Rate(stock["dividend_contribution"]), "累计股息 / 报价，不再投资"),
        ("保守累计总收益", Rate((conservative.sale + sum(conservative.dividends)) / price - 1), "以上三项贡献之和，非年化"),
        ("退出 PE 不扩张 IRR", Rate(stock["no_expansion_irr"]), "退出 PE 取起点与模型较低者；现价诊断，非独立估值"),
    ])
    return Section("筛选状态与临界资本成本", (items, facts, bridge, hurdles), notes)


def _fixed_pe_section(stock, config, paths, inputs):
    price = stock["price"]
    start = stock["start_eps"]
    samples = () if not inputs else inputs.market_pe
    session = stock["quote_time"][:10] if stock.get("quote_time") else None
    positives = [pe for when, pe in samples if pe > 0 and when.isoformat() != session]
    options = [(f"固定 {pe} 倍", float(pe)) for pe in (8, 10, 12, 15, 18)]
    if inputs:
        ttm = inputs.drivers.outlook.ttm.eps * config.scale(start, stock.get("fx"))
        options.append(("报价 / 已实现 TTM 估值 EPS", price / ttm))
    else:
        options.append(("报价 / 年报 EPS（非滚动）", price / start))
    if len(positives) >= 12:
        options.extend((f"历史市场 PE P{p}", float(mult)) for p, mult in
                       zip((25, 50, 75), np.percentile(positives, [25, 50, 75])))
    rows = []
    for label, pe in options:
        comparison = {key: fixed_multiple(path.eps, path.dividends, pe) for key, path in paths.items()}
        stress = comparison["stress"]
        rows.append({"对照 A": label, "固定退出 PE": pe, "基准价": comparison["base"].value(config.target),
                     "双门槛": dual_limit(comparison, config), "压力价": stress.value(config.target),
                     "压力累计损益": Rate(stress.returns(price)["total"]),
                     "报价不高于门槛": price <= dual_limit(comparison, config)})
    history = [{"交易日": when, "市场 PE TTM": pe,
                "纳入历史分位": pe > 0 and when.isoformat() != session} for when, pe in reversed(samples)]
    pe_today = next((pe for when, pe in samples if when.isoformat() == session), None)
    return Section("固定退出 PE 对照 A 与历史分位", (rows, history) if history else (rows,), (
        "固定原 EPS 与股息，只替换卖价为末年 EPS × 固定 PE，不再叠加 CAPM 压缩；测试倍数不是目标倍数。",
        f"东财市场 PE TTM 的当日报值 {amount(pe_today)}，与报价/扣非 TTM EPS 分列，分母可能不同。"
        f"近 36 个完整月份抽取每月最后一个周五，有报价日另列；仅用正历史 PE，当前有 {len(positives)} 期，"
        "至少 12 期才计算分位，不用缺失值填零。市场 PE 分位用于倍数对照，不直接用来回算扣非利润。",
    ))


def _joint_section(stock, config, paths, inputs):
    result = joint_stress(config, stock["start_eps"], stock.get("fx"))
    if not result:
        return None
    combined, terminal = result
    stats = []
    for name, path, cost in (("常规压力", paths["stress"], config.cost), ("经营与资本成本联合压力", combined, terminal.cost)):
        returns = path.returns(stock["price"])
        stats.append({"情景": name, "k": Rate(cost, 4), "稳定期 R": Rate(config.new_return, 4),
                      "末年 EPS": path.eps[-1], "合计实付股息": sum(path.dividends), "退出倍数": path.exit_pe,
                      "卖价": path.sale, "目标折现价": path.value(config.target),
                      "报价买入 IRR": Rate(returns["irr"]), "报价累计损益": Rate(returns["total"])})
    stress_start = inputs.drivers.outlook.paths["stress"]
    sales = stress_start.revenue / stress_start.shares
    rows = []
    for i, (ordinary, joint) in enumerate(zip(config.plans["stress"], config.joint_plan), 1):
        rows.append({"财年": stress_start.year + i, "联合收入增长": Rate(joint.sales / sales - 1),
                     "普通压力营收/股": ordinary.sales, "联合营收/股": joint.sales, "联合利润率": Rate(joint.margin),
                     "联合 EPS": joint.eps, "联合经营现金/股": joint.operating,
                     "联合营运资金占用/股": joint.working_capital, "联合资本付款/股": joint.capex,
                     "联合待弥补缺口/股": joint.shortfall, "联合股息/股": joint.dividend})
        sales = joint.sales
    post = audit_rows([(f"退出后第 {i} 年 FCFE", flow, f"按 {percent(terminal.cost)} 折至卖出日")
                       for i, flow in enumerate(terminal.transition, 1)] +
                      [("稳定再投资率", Rate(terminal.reinvestment_rate), "g / R"),
                       ("稳定首年 FCFE", terminal.first_fcfe, "以联合压力末年 EPS 推算"),
                       ("联合压力除息卖价", terminal.value, "过渡期现值 + 稳定终值现值")])
    return Section("联合压力 · 经营、现金与风险溢价", (stats, rows, post), (
        "以同一压力起点复算：每年收入增速再减 5 个百分点，净利率五年内相对原压力降低 20%，"
        "营运资金占用再升 20%（缺拆分数据则将经营现金转化下调其绝对值的 20%），资本付款不低于原压力和实际 TTM，"
        "股息不超过原压力的一半且仍受资金和缺口限制。现金明细保持财报币，回报与退出按报价币。",
        "k 取原 k + 1 个百分点与 8% 的较高者，R 不上调；重做过渡及终值，不再叠加固定 PE 压缩。"
        "缺现金数据时相应压力项留空，不能视为验证通过。",
    ))


def _margin_section(stock, config, inputs):
    price = stock["price"]
    study = MarginStudy(inputs.drivers, config, config.scale(stock["start_eps"], stock.get("fx")))
    recent = latest_margin(inputs.periods)
    cases = [("原始保守", study.original), ("不高于基准", study.capped),
             ("不高于最近实际单季", None if recent is None else min(study.original, recent)),
             ("下降 2 个百分点", study.original - .02), ("下降 5 个百分点", study.original - .05)]
    rows, grid = [], []
    costs = [config.cost, config.cost + .005, config.cost + .01, .08, .10]
    if inputs.risk:
        costs.extend(k for *_, k in risk_windows(inputs.risk) if k and isfinite(k) and k > PERPETUAL_GROWTH)
    columns = {f"k={k:.4%}": k for k in reversed(costs)}
    for name, margin in cases:
        plan = study.plan(margin) if margin is not None and margin > 0 else None
        path = price_plan(plan, config, study.scale, config.cost) if plan else None
        if plan:
            grid.append({"保守净利率 × k": name, "末年净利率": Rate(margin, 4),
                         **{key: price_plan(plan, config, study.scale, k).value(config.floor)
                            for key, k in reversed(columns.items())}})
        rows.append({"保守情景": name, "末年净利率": Rate(margin, 4), "末年 EPS": path.eps[-1] if path else None,
                     "累计股息": sum(path.dividends) if path else None, "退出 PE": path.exit_pe if path else None,
                     "底线折现价": path.value(config.floor) if path else None,
                     "目标折现价": path.value(config.target) if path else None,
                     "现价 IRR": Rate(path.returns(price)["irr"] if path else None),
                     "保守底线": ("缺单季数据" if margin is None else "亏损或零利润，需核验恢复" if not path else
                                 "通过" if path.value(config.floor) >= price else "未通过")})
    limits = [{"保守路径": label, "年化": Rate(rate), "临界净利率": Rate(margin, 4), "临界末年 EPS": eps,
               "净利率余量（百分点）": (study.original - margin) * 100 if margin is not None else None,
               "状态": status} for label, rate, margin, eps, status in study.boundaries(price)]
    recovery = [{"突破起点上限诊断": label, "年化": Rate(rate), "所需末年净利率": Rate(margin, 4),
                 "所需末年 EPS": eps, "状态": status}
                for label, rate, margin, eps, status in study.boundaries(price, recovery=True)]
    return Section("保守净利率 · 经营重算与临界条件", (rows, limits, recovery, grid), (
        "突破上限仅作恢复诊断，测试至 100%（或更高的起点），不改变筛选。矩阵按保守底线折现，每列重算过渡和终值；"
        + ("R 随 k。" if config.return_linked else "R 固定。"),
        f"最近单季净利率 {percent(recent)}，起点上限 {percent(study.drivers.outlook.paths['conservative'].margin)}。"
        "保留原需求、资金和派息规则，至持有期末或第 5 年（取较早者）线性达到测试值，重算过渡及退出。",
        "只判断保守路径，非双门槛。临界值在起点利润率的 1/32 至 100% 范围采样检查单调性后求解。",))


def sensitivity_sections(stock, config, paths, inputs):
    if inputs and config.automatic_margin:
        yield _margin_section(stock, config, inputs)
    if inputs and config.plans:
        scale = config.scale(stock["start_eps"], stock.get("fx"))
        policies = []
        for label, key, plan, path in policy_paths(inputs, config, scale):
            rate = config.target if key == "base" else config.floor
            _, net, peak = list(cash_differences(plan))[-1]
            policies.append({"派息政策": label, "情景": SCENARIO_LABELS[key], "末年 EPS": path.eps[-1],
                             "累计股息": sum(path.dividends), "股息现值": present_value(path.dividends, rate),
                             "累计留存/股": sum(y.retained for y in plan) * scale,
                             "累计分红后现金差额/股": net * scale if net is not None else None,
                             "最大累计现金缺口/股": peak * scale if peak is not None else None,
                             "退出 PE": path.exit_pe, "卖价": path.sale, "条件价": path.value(rate),
                             "现价 IRR": Rate(path.returns(stock["price"])["irr"])})
        yield Section("派息政策 · 经营联动对照", (policies,), (
            "报价币。基准按目标、保守按底线折现。除停派外沿用计划派息率；限制为上限而非承诺。"
            "实际停派重算留存和增长，有别于仅剔除股息贡献。人工固定增速仅列本次路径，缺 DPS 不测股息上限。",))
    price, start, base = stock["price"], stock["start_eps"], paths["base"]
    ratios = tuple(dividend / eps for eps, dividend in zip(base.eps, base.dividends))
    reverse = []
    for label, cost, new_return in (("本次假设", config.cost, config.new_return), ("对照", 0.10, 0.15)):
        plan = config.plans["base"] if config.plans else None
        multiple = projected_terminal(base.eps[-1], cost, new_return, plan).value / base.eps[-1]
        reverse.append({
            "条件": label, "k": Rate(cost), "稳定期 R": Rate(new_return), "固定退出 PE": multiple,
            "起点 EPS": start, "目标所需 EPS 复合增速": Rate(required_eps_growth(
                start, price, config.target, ratios, multiple)),
            "底线所需 EPS 复合增速": Rate(required_eps_growth(start, price, config.floor, ratios, multiple)),
        })
    yield Section("现价反推 · 达标所需 EPS 复合增速", (reverse,), (
        f"按报价 {amount(price)}，目标 {percent(config.target)}、底线 {percent(config.floor)}。"
        "固定基准路径各年实付比例及各档退出 PE，求使股息与卖价现值等于报价的恒定 EPS 年增速。"
        "不重新推演经营及资金预算，不是盈利预测。",))
    costs = [config.cost, config.cost - 0.005, config.cost + 0.005, config.cost + 0.01, 0.06, 0.08, 0.10, 0.11]
    if inputs and inputs.risk:
        costs.extend(k for *_, k in risk_windows(inputs.risk) if k is not None and isfinite(k))
    grid = []
    for cost in dict.fromkeys(costs):
        if cost <= PERPETUAL_GROWTH:
            continue
        options = [("R 固定", config.new_return), ("R = k", cost)]
        if cost == config.cost:
            options.extend(("R 单变量", r) for r in (0.10, 0.15, 0.20, 0.25) if r != config.new_return)
        elif cost > config.cost:
            options.append(("k 上升、R 下行", PERPETUAL_GROWTH + 0.8 * (config.new_return - PERPETUAL_GROWTH)))
        for method, new_return in options:
            compared = reprice(config, paths, cost, new_return, ("base", "conservative", "stress"))
            limit = dual_limit(compared, config)
            stress = compared["stress"]
            grid.append({"测试类型": method, "k": Rate(cost, 4), "稳定期 R": Rate(new_return, 4),
                         "稳定期再投资率": Rate(PERPETUAL_GROWTH / new_return),
                         "初筛基准": compared["base"].value(config.target),
                         "保守上限": compared["conservative"].value(config.floor), "双门槛": limit,
                         "压力退出 PE": stress.exit_pe, "压力累计损益": Rate((stress.sale + sum(stress.dividends)) / price - 1),
                         "报价不高于门槛": price <= limit})
    yield Section("资本成本与稳定期回报敏感性", (grid,), (
        "固定持有期 EPS 和实付股息，分开测试 R 固定、R=k 与 k 上升且 R 向 g 下行 20% 的情形，"
        "每档重算过渡现金及卖价。k 测试含 +0.5、+1 个百分点、6%、8% 和有效 CAPM 窗口；"
        "不把测试档位视为置信区间。",))
    yield _fixed_pe_section(stock, config, paths, inputs)
    prices, returns = [], []
    for growth in (-10, -5, 0, 5, 10, 15, 20, 25, 30):
        eps = tuple(start * (1 + growth / 100) ** i for i in range(1, config.years + 1))
        values = {"EPS 年增": f"{growth}%"}
        annualized = values.copy()
        for pe in (8, 10, 12, 15, 18, 20, 25, 30):
            path = Path(eps, base.dividends, eps[-1] * pe)
            values[f"退出 {pe} 倍"] = path.value(config.target)
            annualized[f"退出 {pe} 倍"] = Rate(path.returns(price)["irr"])
        prices.append(values)
        returns.append(annualized)
    yield Section("EPS 年增 × 退出 PE · 条件价格与现价 IRR", (prices, returns), (
        f"上表按目标 {percent(config.target)} 折现，下表为现价买入年化收益。固定基准逐年股息金额，"
        "不重估融资、分红能力或稀释，不代表经营预测。",))
    if inputs and (stress := _joint_section(stock, config, paths, inputs)):
        yield stress
    growth = []
    options = [(f"{i}%", [i / 100] * config.years) for i in (-10, -5, 0, 3, 5, 10, 15, 20, 25)]
    if config.years == 5:
        options.append(("30% → 25% → 20% → 15% → 10%", [0.30, 0.25, 0.20, 0.15, 0.10]))
    for label, rates in options:
        eps = []
        for rate in rates:
            eps.append((eps[-1] if eps else start) * (1 + rate))
        path = Path(tuple(eps), tuple(e * r for e, r in zip(eps, ratios)), eps[-1] * base.exit_pe)
        growth.append({"EPS 增速测试": label, "末年 EPS": eps[-1], "目标上限": path.value(config.target),
                       "报价买入 IRR": Rate(path.returns(price)["irr"])})
    yield Section("EPS 增长敏感性", (growth,), ("仅替换增速，固定基准各年实付比例与退出 PE。",))


def price_section(paths, price, target, floor, currency, title, upper, labels, weights=None):
    prices = five_prices(paths, target, floor, weights)
    returns = {name: path.returns(price) for name, path in paths.items()}
    irr = {name: Rate(result["irr"]) for name, result in returns.items()}
    notes = []
    if prices["dual"] is not None:
        irr["dual"] = f"{percent(returns['base']['irr'])} / {percent(returns['conservative']['irr'])}"
        conservative = paths["conservative"].value(floor)
        notes.append(f"双门槛 = min（基准按 {percent(target)} 折现的 {amount(prices['base'])}，"
                     f"保守按 {percent(floor)} 折现的 {amount(conservative)}）= {amount(prices['dual'])} {currency}")
    if "stress" in returns:
        notes.append(f"压力情景累计损益（股息不再投资）：{percent(returns['stress']['total'])}")
    rows = [{
        "输出": labels[name], upper: ("未启用" if name == "combined" and value is None else
                                 "不适用" if name == "repair" and value is None else value),
        "按测试价买入 IRR": irr.get(name),
    } for name, value in prices.items()]
    return Section(f"{title}（{currency}）", (rows,), tuple(notes)), returns


def repair_section(paths, price, target, cash=None, trial=True):
    holding = (holding_period_repair(cash["base"], cash["repair"]) if cash else
               replace(paths["repair"], sale=paths["base"].sale))
    rows = [("基准", paths["base"]), ("仅持有期修复", holding), ("持续修复", paths["repair"])]
    comparison = [{
        "路径": name, "股息现值": present_value(path.dividends, target), "卖价": path.sale,
        "试算上限" if trial else "条件上限": path.value(target), "IRR": Rate(path.returns(price)["irr"]),
    } for name, path in rows]
    return Section("修复持续性 · 仅持有期与持续修复", (comparison,), (
        "仅持有期修复保留修复路径的实收股息和退出净权益，卖出后经营价值回到基准。"
        f"持续修复增加的现值：{amount(paths['repair'].value(target) - holding.value(target))}。",
    ))


def annual_rows(path, rate):
    return [{
        "预测年": year, "EPS": eps, "每股股息": dividend, "除息卖价": path.sale if year == path.years else None,
        "折现因子": 1 / (1 + rate) ** year, "每股股息现值": dividend / (1 + rate) ** year,
        "每股合计现值": (dividend + (path.sale if year == path.years else 0)) / (1 + rate) ** year,
    } for year, (eps, dividend) in enumerate(zip(path.eps, path.dividends), 1)]


def exit_rows(path, terminal, currency, rate, cash=None):
    if not terminal:
        rows = [("退出年 EPS", path.eps[-1], currency), ("除息卖价 S", path.sale, "退出年 EPS × 输入的退出 PE")]
    else:
        last = path.years + len(terminal.transition)
        rows = [
            ("卖出年 n / 逐年经营末年 Y", f"{path.years} / {last}", f"首个稳定年为第 {last + 1} 年"),
            ("永续增长 g", Rate(PERPETUAL_GROWTH), "固定"),
            ("股权资本成本 k", Rate(terminal.cost), "稳定期假设"),
            ("新增股权投资回报率 R", Rate(terminal.return_on_new_equity), "稳定期假设，不用历史 ROE 代替"),
            ("首个稳定年可持续盈利 E", terminal.earnings,
             "财报币总额" if cash else f"每股 {currency}，退出年 EPS × (1 + g)^{len(terminal.transition) + 1}"),
            ("稳定期再投资率 b", Rate(terminal.reinvestment_rate), "g / R"),
            ("稳定期首年净再投资 I", terminal.earnings * terminal.reinvestment_rate, "E × b"),
            ("稳定期首年 FCFE", terminal.first_fcfe, "E − I"),
        ]
        rows.extend((f"退出后第 {n} 年 FCFE", flow, f"折至卖出日 {amount(flow / (1 + terminal.cost)**n)}")
                    for n, flow in enumerate(terminal.transition, 1))
        rows.extend([
            ("过渡期现值", terminal.transition_pv, "只计入卖价，不追加持有期股息"),
            ("退出时持续经营价值 T", terminal.value, "过渡期现值 + F首稳 / (k − g) / (1 + k)^(Y − n)"),
        ])
        if cash:
            operating_pv = per_share(terminal.value, cash.exit_shares, cash.exit_fx) / (1 + rate) ** path.years
            equity_pv = per_share(cash.net_equity, cash.exit_shares, cash.exit_fx) / (1 + rate) ** path.years
            limit = path.value(rate)
            rows.extend([
                ("退出估值余额 B", cash.ledger[-1]["balance"], f"实现比例 q = {percent(cash.realization)}"),
                ("独立净权益", cash.independent_assets, "未重复计价的资产减负担"),
                ("退出时另计净权益 Z", cash.net_equity, "q × B + 独立净权益"),
                ("退出对应股数", cash.exit_shares, "与财报金额数量级一致"),
                ("退出汇率 x", cash.exit_fx, f"每 1 {currency} 所对应的财报币"),
                ("除息卖价 S", path.sale, "(T + Z) / 退出股数 / x"),
                ("持续经营每股现值", operating_pv, f"占比 {percent(operating_pv / limit if limit else None)}"),
                ("另计权益每股现值", equity_pv, f"占比 {percent(equity_pv / limit if limit else None)}"),
            ])
        else:
            rows.append(("除息卖价 S", path.sale, "初筛不加回无证据的留存或独立资产"))
    rows.append(("退出 PE", path.exit_pe, "S / 退出年 EPS；仅 EPS 为正时显示"))
    return audit_rows(rows)


def reverse_rows(path, price, rate, currency, returns, terminal, cash=None, *, plan=None):
    reverse = reverse_price(path, price, rate, cash=cash, terminal=terminal)
    items = [
        ("测试买价 P", price, currency),
        ("卖价等式解", reverse["sale_equation"], "(P − 股息现值) × (1 + 折现率)^年数"),
        ("所需除息卖价", reverse["sale"], "取等式解与 0 中的较大者"),
        ("所需退出 PE", reverse["pe"], "所需卖价 / 末年 EPS"),
        ("路径 IRR", Rate(returns["irr"]), "使股息与卖价现值等于 P 的年化收益"),
        ("股息不再投资的财富年化", Rate(returns["wealth_annualized"]), "以实际累计股息和卖价计算"),
        ("累计损益", Rate(returns["total"]), "股息不再投资"),
    ]
    if not terminal:
        items.extend([
            ("所需首年 EPS", reverse.get("first_eps"), "EPS 路径比例、派息率、退出 PE 不变"),
            ("所需末年 EPS", reverse.get("last_eps"), "固定前期股息、末年派息率和退出 PE"),
            ("全部股息固定时的末年 EPS", reverse.get("fixed_dividends_eps"), "所需卖价 / 退出 PE"),
        ])
    else:
        new_return, status = (linked_return_for_sale(path.eps[-1], reverse["sale"], terminal.cost, plan) if plan
                              else (reverse["new_equity_return"], reverse["status"]))
        scope = "（固定原过渡现金流，仅对照）" if plan else ""
        items.extend([
            ("稳定年现金流等式解" + scope, reverse["fcfe_equation"],
             "(S需 × 退出股数 × x − Z − 过渡现值) × (1 + k)^(Y − n) × (k − g)" if cash else
             "(S需 − 过渡现值) × (1 + k)^(Y − n) × (k − g)"),
            ("所需首个稳定年 FCFE" + scope, reverse["stable_fcfe"], "财报币总额" if cash else f"每股 {currency}"),
            ("所需新增股权投资回报率 R", Rate(new_return), status),
        ])
    return audit_rows(items)
