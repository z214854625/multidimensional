"""Offline stock reports built solely from a completed screening snapshot."""

import csv
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from html import escape
from io import BytesIO, StringIO
from math import isfinite
import re
from zipfile import ZIP_DEFLATED, ZipFile

from core.stock_valuation import PERPETUAL_GROWTH, present_value
from core.valuation_audit import (
    SCENARIO_LABELS, SCREEN_LABELS, Rate, Section, annual_rows, audit_rows, comparison_sections, display, estimate_sections,
    exit_rows, input_section, operating_section, parameter_values, price_section, repair_section, reverse_rows,
    screening_section, sensitivity_sections,
)
from core.valuation_comparison import screen_labels, relative_gap
from core.valuation_estimates import Estimate, PARAMETER_NAMES
from core.valuation_market import INDEXES, MARKETS, SCOPES
from core.valuation_screen import IndependentConfig, ScreenConfig, projected_paths


@dataclass(frozen=True)
class StockReport:
    filename: str
    title: str
    subtitle: str
    metrics: dict
    sections: tuple[Section, ...]


def _projections(stock, config, inputs, benchmark):
    price, currency = stock["price"], stock["currency"]
    paths, terminals = projected_paths(stock["start_eps"], config, fx=stock.get("fx"))
    yield screening_section(stock, config, paths, benchmark)
    summary, returns = price_section(paths, price, config.target, config.floor, currency,
                                     "批量初筛假设", "初筛上限", SCREEN_LABELS)
    yield summary
    yield from comparison_sections(stock, config, paths, terminals)
    if "repair" in paths:
        yield repair_section(paths, price, config.target)
    if config.plans:
        yield operating_section(config, inputs, stock["report_currency"])
    totals, annual, exits, reverse = [], [], [], []
    for key, path in paths.items():
        name, terminal = SCENARIO_LABELS[key], terminals[key]
        rate = config.floor if key == "conservative" else config.target
        limit = path.value(rate)
        sale_pv = path.sale / (1 + rate) ** path.years
        totals.append({
            "经营情景": name, "年化折现率": Rate(rate), "股息现值": present_value(path.dividends, rate),
            "退出价现值": sale_pv, "卖价现值占比": Rate(sale_pv / limit if limit else None),
            "初筛上限": limit, "路径 IRR": Rate(returns[key]["irr"]),
        })
        for table, rows in (
            (annual, annual_rows(path, rate)),
            (exits, exit_rows(path, terminal, currency, rate)),
            (reverse, reverse_rows(path, price, rate, currency, returns[key], terminal,
                                   plan=config.plans[key] if config.plans else None)),
        ):
            table.extend({"经营情景": name, **row} for row in rows)
    label = "四情景" if "repair" in paths else "适用情景"
    yield Section(f"{label}现值（每股 {currency}）", (totals,), (
        "保守情景按保守底线折现，其余情景按目标年化折现。年末收股息，末年除息后卖出。",
    ))
    yield Section("逐年计算", (annual,), (
        ("EPS 与股息取自逐年经营及分配预算，按本次汇率折算。" if config.plans else
         "EPS = 起点 EPS × (1 + 情景年增率)^预测年。每股股息 = EPS × 派息率。"),
        "折现因子 = 1 / (1 + 年化折现率)^预测年。每股合计现值 = (股息 + 当年卖价) × 折现因子。",
    ))
    yield Section("退出估值", (exits,))
    yield Section("现价反推与回报", (reverse,))
    yield from sensitivity_sections(stock, config, paths, inputs)


def build_report(snapshot, stock):
    market, code = stock["market"], stock["code"]
    universe, quotes, reports, estimates = snapshot["inputs"][market]
    settings = snapshot["settings"]
    independent = isinstance(settings, IndependentConfig)
    mode = "逐股估值" if independent else "统一参数"
    scope = snapshot["scope"]
    scope_name = SCOPES[scope] if scope in SCOPES else f"{INDEXES[scope][0]}（{scope}）"
    stamp = datetime.fromisoformat(snapshot["time"])
    filename = re.sub(r"[^\w.-]", "_", f"{market}_{code}_{stock['name']}")[:80]
    filename = f"测算明细_{filename}_{stamp:%Y%m%d_%H%M%S}"
    title = f"{stock['name']}（{market}:{code}）测算明细报告"
    subtitle = f"{MARKETS[market]} · {scope_name} · {mode} · 采集完成 {snapshot['time']}"
    quote, report = quotes.get(code), reports[stock["report_code"]]
    inputs = estimates.get(stock["report_code"])
    metrics = {}
    if quote:
        metrics[f"行情报价 ({quote.currency})"] = quote.price
    notes = ["条件初筛，非正式 B 五价。报价可能延迟。预测期汇率不变，不含税费，未核验逐股资本预算。"]
    assumptions = audit_rows([
        ("持有年数", settings.years, "年末收款"), ("目标年化", Rate(settings.target), "基准、持续修复、压力"),
        ("保守底线", Rate(settings.floor), "保守"), ("永续增长 g", Rate(PERPETUAL_GROWTH), "常规估值"),
        ("报价时间", quote.time.isoformat(timespec="seconds") if quote else None, "数据源时间"),
        ("财报币种", report.currency, report.industry or "行业未提供"),
    ])
    assumptions.append({"项目": "筛选模型版本", "数值": snapshot.get("model", "未记录"), "口径或来源": "快照版本"})
    custom = snapshot["individual"].get((market, code), {})
    if independent:
        if not isinstance(inputs, Estimate):
            raise ValueError("本次筛选没有该股的参数推导记录")
        if inputs.blockers:
            notes.insert(0, "财务口径待核验：所有滚动数据、分位数及估值仅为隔离试算，不计入有效候选。" + "；".join(inputs.blockers))
        parameters, *history = estimate_sections(inputs, settings.overrides, custom, market, report.currency)
    else:
        history = []
        defaults = parameter_values(ScreenConfig())
        parameters = Section("统一情景假设", ([{
            "参数": PARAMETER_NAMES[key], "最终采用": Rate(value), "统一默认值": Rate(defaults[key]),
        } for key, value in parameter_values(settings).items()],))
    if "threshold" in stock:
        benchmark = snapshot.get("benchmark", "threshold")
        label = screen_labels(independent)[benchmark]
        assumptions.append({"项目": "筛选依据", "数值": label, "口径或来源": "本次结果过滤条件"})
        if benchmark != "threshold":
            metrics.update({label: stock[benchmark], "报价相对筛选价": Rate(relative_gap(stock, benchmark))})
        metrics.update({"初筛门槛": stock["threshold"], "报价相对门槛": Rate(stock["gap"]), "综合筛选状态": stock["status"]})
        metrics["统一目标收益门槛"] = stock["uniform_target"]
        metrics["基准条件价"] = stock["base"]
        metrics.update({"财务资格": stock["data_status"], "保守起点 PE": stock["initial_pe"],
                        "保守退出 PE": stock["exit_pe"], "不扩张 IRR": Rate(stock["no_expansion_irr"]),
                        "基准及保守现金": stock["funding_check"]})
        if independent:
            ttm = inputs.drivers.outlook.ttm.eps / stock["fx"]
            metrics.update({"统一目标＋利润率＋多窗口稳健门槛": stock["margin_robust_target"],
                            ("待核验 TTM PE" if inputs.blockers else "已实现 TTM PE"): stock["price"] / ttm,
                            "基准起点 PE": stock["price"] / stock["start_eps"],
                            "多窗口资本成本稳健门槛": stock["robust"], "资本成本稳定性": stock["cost_stability"],
                            "窗口 k 范围": stock["cost_range"]})
        config = settings.resolve(inputs, custom) if independent else settings
        sections = [input_section(stock, universe.source, universe.as_of, inputs), parameters,
                    *_projections(stock, config, inputs, benchmark)]
        notes.append("报价相对门槛 = (行情报价 − 初筛门槛) / 初筛门槛。")
    elif independent:
        missing = inputs.missing({**settings.overrides, **custom})
        reason = "、".join(PARAMETER_NAMES[key] for key in missing) or "有效行情、财报或汇率"
        notes.insert(0, f"待核验：{reason}。本次未计价。")
        assumptions.extend(audit_rows([
            ("名单来源", universe.source, universe.as_of or "无日期"),
            ("财报 EPS", report.eps, f"{report.end} · {report.basis}"),
            ("最新滚动 EPS", inputs.rolling[-1].eps, inputs.rolling[-1].end),
        ]))
        sections = [parameters]
    else:
        raise ValueError("统一参数模式没有该股的筛选结果")
    overview = Section("测算条件", (assumptions,), tuple(notes))
    return StockReport(filename, title, subtitle, metrics, (overview, *sections, *history))


_STYLE = """
*{box-sizing:border-box}body{margin:0;color:#202c34;background:white;font:14px/1.6 system-ui,'Microsoft YaHei',sans-serif;
font-variant-numeric:tabular-nums}main{margin:auto;max-width:1240px;padding:32px 24px}
header{border-top:4px solid #167568}h1{font-size:24px;margin:16px 0 4px}p{margin:6px 0;color:#4c5d68}
dl{display:flex;flex-wrap:wrap;gap:16px 56px;padding:16px 0;border-block:1px solid #d9e3e2}
dt{color:#52616a}dd{margin:0;font-size:22px;font-weight:650;color:#106559}
nav{display:flex;flex-wrap:wrap;gap:6px 18px}a{color:#0a665c;text-underline-offset:3px}
nav a{max-width:100%}header{overflow-wrap:anywhere}
section{margin:28px 0}h2{font-size:17px;margin:0 0 10px;border-left:3px solid #167568;padding-left:10px}
.scroll{overflow-x:auto;margin-bottom:10px}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid #dde5e7;vertical-align:top;white-space:nowrap}
th{background:#eef3f4}tbody tr:nth-child(even){background:#f7f9fa}.num{text-align:right}
td:last-child:not(.num){min-width:12em;white-space:normal;overflow-wrap:anywhere}
.audit th:first-child{width:25%}.audit th:nth-child(2){width:23%}
@media(max-width:600px){main{padding:16px}h1{font-size:20px}dd{font-size:18px}dl{gap:12px 24px}
.audit{table-layout:fixed}.audit th,.audit td{white-space:normal;overflow-wrap:anywhere;min-width:0;padding:6px}
.audit th:nth-child(2){width:32%}}
@page{size:A4 landscape;margin:12mm}
@media print{main{padding:0}nav{display:none}h2,thead{break-after:avoid}tr{break-inside:avoid}
.scroll{overflow:visible}table{font-size:8pt}th,td,td:last-child:not(.num){min-width:0;white-space:normal;
overflow-wrap:anywhere;padding:4px}p{font-size:9pt}thead{display:table-header-group}}
"""


def _html_table(rows):
    if not rows:
        return "<p>无可用记录</p>"
    audit = tuple(rows[0]) == ("项目", "数值", "口径或来源")
    table = '<table class="audit">' if audit else "<table>"
    parts = [f'<div class="scroll">{table}<thead><tr>']
    attributes = {
        key: ' class="num"' if key == "数值" or isinstance(value, (int, float, Rate)) else ""
        for key, value in rows[0].items()
    }
    parts.extend(f"<th{attr}>{escape(key)}</th>" for key, attr in attributes.items())
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        parts.extend(f"<td{attr}>{escape(display(row[key]))}</td>" for key, attr in attributes.items())
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def report_html(report):
    title = escape(report.title)
    parts = [
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{title}</title><style>{_STYLE}</style></head><body><main>",
        f"<header><h1>{title}</h1><p>{escape(report.subtitle)}</p></header><dl>",
    ]
    parts.extend(f"<div><dt>{escape(k)}</dt><dd>{escape(display(v))}</dd></div>" for k, v in report.metrics.items())
    parts.append("</dl><nav>")
    parts.extend(f'<a href="#s{i}">{escape(s.title)}</a>' for i, s in enumerate(report.sections))
    parts.append("</nav>")
    for i, section in enumerate(report.sections):
        parts.append(f'<section id="s{i}"><h2>{escape(section.title)}</h2>')
        parts.extend(f"<p>{escape(note)}</p>" for note in section.notes)
        parts.extend(_html_table(rows) for rows in section.tables)
        parts.extend(f'<a href="{escape(url)}" rel="noreferrer">{escape(text)}</a> ' for text, url in section.links)
        parts.append("</section>")
    parts.append("</main></body></html>")
    return "".join(parts).encode("utf-8")


def _csv_value(value):
    if isinstance(value, Rate):
        return "" if value.value is None or not isfinite(value.value) else f"{Decimal(str(value.value)) * 100:f}%"
    if isinstance(value, float) and not isfinite(value):
        return ""
    if isinstance(value, bool):
        return display(value)
    # Provider names, notes and labels must remain text when opened in Excel.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def report_csv(report):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow([_csv_value(report.title)])
    writer.writerow([report.subtitle])
    for key, value in report.metrics.items():
        writer.writerow([key, _csv_value(value)])
    for section in report.sections:
        writer.writerow([])
        writer.writerow([section.title])
        for note in section.notes:
            writer.writerow([_csv_value(note)])
        for rows in section.tables:
            if rows:
                writer.writerow(rows[0].keys())
                writer.writerows([_csv_value(v) for v in row.values()] for row in rows)
        writer.writerows(section.links)
    return buffer.getvalue().encode("utf-8-sig")


def reports_zip(snapshot, matches):
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for row in matches.itertuples(index=False, name=None):
            report = build_report(snapshot, dict(zip(matches.columns, row)))
            archive.writestr(report.filename + ".html", report_html(report))
            archive.writestr(report.filename + ".csv", report_csv(report))
    return buffer.getvalue()
