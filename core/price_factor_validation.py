"""Matched-cohort price-factor experiments, not an optimizer or OOS claim."""

from dataclasses import asdict, replace
import hashlib
import json

import numpy as np
import pandas as pd

from core.factors import FACTOR_NAMES, FactorConfig, factor_diagnostics, factor_panel
from core.market_benchmarks import compare_index
from core.portfolio_backtest import PortfolioConfig, run_validation
from core.research_data import normalize_prices, price_fingerprint


VARIANTS = {
    "momentum": (1, 0, 0),
    "reversal": (0, 1, 0),
    "low_volatility": (0, 0, 1),
    "momentum_low_volatility": (1, 0, 1),
    "momentum_reversal": (1, 1, 0),
    "reversal_low_volatility": (0, 1, 1),
    "all_three": (1, 1, 1),
}
VARIANT_LABELS = {
    "momentum": "中期动量", "reversal": "短期反转", "low_volatility": "低波动",
    "momentum_low_volatility": "动量+低波动", "momentum_reversal": "动量+反转",
    "reversal_low_volatility": "反转+低波动", "all_three": "三因子等权",
}


def variant_config(name, windows=FactorConfig()):
    weights = dict(zip((factor + "_weight" for factor in FACTOR_NAMES), VARIANTS[name]))
    return replace(windows, **weights)


def audit_inputs(prices, config):
    """Clip the uneven tail, but retain and disclose internal missing sessions."""
    config.validate()
    prices = normalize_prices(prices)
    source_fingerprint = price_fingerprint(prices)
    common_end = min(frame.index[-1] for frame in prices.values())
    if config.end:
        common_end = min(common_end, pd.Timestamp(config.end))
    clipped = {code: frame.loc[:common_end].copy() for code, frame in prices.items()}
    if any(frame.empty for frame in clipped.values()):
        raise ValueError("No overlapping history for all selected stocks.")
    calendar = pd.DatetimeIndex(sorted(set().union(*(frame.index for frame in clipped.values()))))
    if config.start:
        calendar = calendar[calendar >= pd.Timestamp(config.start)]
    if len(calendar) < 2:
        raise ValueError("Common research window has fewer than two sessions.")
    coverage, gaps = [], []
    for code, frame in clipped.items():
        missing = calendar.difference(frame.index)
        before_listing = missing[missing < frame.index[0]]
        internal = missing[missing >= frame.index[0]]
        observed = frame.reindex(calendar)
        coverage.append({
            "code": code, "source_start": str(prices[code].index[0].date()),
            "source_end": str(prices[code].index[-1].date()),
            "used_end": str(frame.index[-1].date()), "observed_sessions": int(observed.close.notna().sum()),
            "missing_sessions": len(missing), "pre_history_sessions": len(before_listing),
            "internal_missing_sessions": len(internal),
            "zero_volume_sessions": int(observed.volume.eq(0).sum()),
            "one_price_sessions": int(observed.high.eq(observed.low).sum()),
            "trimmed_tail_rows": len(prices[code]) - len(frame),
        })
        gaps.extend({
            "code": code, "date": str(day.date()),
            "kind": "pre_history" if day < frame.index[0] else "unverified_missing_bar",
        } for day in missing)
    return clipped, {
        "requested_start": config.start, "requested_end": config.end,
        "common_end": str(common_end.date()), "calendar_sessions": len(calendar),
        "source_fingerprint": source_fingerprint, "used_fingerprint": price_fingerprint(clipped),
        "coverage": pd.DataFrame(coverage), "gaps": pd.DataFrame(gaps, columns=["code", "date", "kind"]),
        "calendar_policy": "Union of observed stock sessions; checked against saved indices when available.",
    }


def account_audit(book):
    """Independently reconcile the exported ledger against every daily account."""
    curve = book["equity"].set_index("date")
    completed = book["orders"].query("status == 'Completed'").copy()
    if completed.empty:
        flows = pd.Series(0.0, index=curve.index)
        fees = pd.Series(0.0, index=curve.index)
    else:
        completed["cash_flow"] = np.where(
            completed.side.eq("sell"), completed.notional, -completed.notional,
        ) - completed.commission
        flows = completed.groupby("date").cash_flow.sum().reindex(curve.index, fill_value=0)
        fees = completed.groupby("date").commission.sum().reindex(curve.index, fill_value=0)
    expected_cash = book["metrics"]["initial_cash"] + flows.cumsum()
    holdings = book["holdings"]
    held_value = holdings.groupby("date").value.sum().reindex(curve.index, fill_value=0)
    orders = book["orders"]
    next_dates = pd.Series(curve.index[1:], index=curve.index[:-1])
    execution_ok = orders.empty or (
        orders.signal_date.map(next_dates).eq(orders.date).all()
    )
    cash_error = float((curve.cash - expected_cash).abs().max())
    equity_error = float((curve.equity - curve.cash - held_value).abs().max())
    fee_error = float((curve.commission - fees).abs().max())
    slips = completed.groupby("date").slippage_cost.sum().reindex(curve.index, fill_value=0)
    slip_error = float((curve.slippage_cost - slips).abs().max())
    codes = sorted(set(completed.code) | set(holdings.code))
    unit_error, unit_tolerance = 0.0, 1e-10
    if codes:
        signed = completed.assign(signed_units=np.where(
            completed.side.eq("buy"), completed.units, -completed.units,
        ))
        expected_units = signed.pivot_table(
            index="date", columns="code", values="signed_units", aggfunc="sum",
        ).reindex(index=curve.index, columns=codes).fillna(0.0).cumsum()
        actual_units = holdings.pivot_table(
            index="date", columns="code", values="units", aggfunc="sum",
        ).reindex(index=curve.index, columns=codes).fillna(0.0)
        unit_error = float((actual_units - expected_units).abs().to_numpy().max())
        unit_tolerance = max(1.0, float(expected_units.abs().to_numpy().max())) * 1e-10
    expected_returns = curve.equity.pct_change(fill_method=None).fillna(0.0)
    nav_error = float((curve.nav - curve.equity / book["metrics"]["initial_cash"]).abs().max())
    return_error = float((curve.daily_return - expected_returns).abs().max())
    tolerance = book["metrics"]["initial_cash"] * 1e-8
    finite = bool(np.isfinite(curve[["equity", "cash", "nav", "daily_return"]]).all().all())
    long_only = bool(holdings.empty or (holdings.units >= -1e-10).all())
    passed = bool(
        finite and long_only and execution_ok and curve.cash.min() >= -tolerance
        and max(cash_error, equity_error, fee_error, slip_error) <= tolerance
        and unit_error <= unit_tolerance and max(nav_error, return_error) <= 1e-10
    )
    return {
        "passed": passed, "next_session_only": bool(execution_ok), "finite": finite,
        "long_only": long_only, "min_cash": float(curve.cash.min()),
        "max_cash_error": cash_error, "max_equity_error": equity_error,
        "max_fee_error": fee_error, "max_slippage_error": slip_error,
        "max_units_error": unit_error, "max_nav_error": nav_error,
        "max_daily_return_error": return_error,
    }


def _scenario_plan(prices, config, full_sensitivity):
    variants = list(VARIANTS)
    rows = []

    def add(family, variant, cost="base", multiplier=1.0, **changes):
        row = {
            "id": f"case_{len(rows) + 1:03d}", "family": family, "variant": variant,
            "cost": cost, "cost_multiplier": multiplier, "excluded_code": None,
        }
        row.update(changes)
        rows.append(row)

    for variant in variants:
        add("primary", variant)
    if not full_sensitivity:
        return rows
    # Fixed experiments are all retained, never ranked to pick a trading model.
    frequencies = sorted({5, 10, config.rebalance_every})
    for variant in variants:
        for every in frequencies:
            for cost, multiplier in [("zero", 0.0), ("base", 1.0), ("stress_2x", 2.0)]:
                if every == config.rebalance_every and cost == "base":
                    continue
                add("cost_frequency", variant, cost, multiplier, rebalance_every=every)
        for top_n in sorted({max(1, config.top_n - 1), min(len(prices), config.top_n + 1)} - {config.top_n}):
            add("holding_count", variant, top_n=top_n, min_universe=max(config.min_universe, top_n))
        first = max(pd.Timestamp(config.start) if config.start else min(f.index[0] for f in prices.values()),
                    min(f.index[0] for f in prices.values()))
        last = pd.Timestamp(config.end)
        for year in range(first.year, last.year + 1):
            start, end = max(first, pd.Timestamp(year, 1, 1)), min(last, pd.Timestamp(year, 12, 31))
            add("time_block", variant, start=str(start.date()), end=str(end.date()))
    if len(prices) - 1 >= config.min_universe:
        for code in sorted(prices):
            for variant in variants:
                add("leave_one_out", variant, excluded_code=code)
    return rows


def _summary_row(case, result):
    meta = result["metadata"]
    strategy, baseline = result["strategy"]["metrics"], result["baseline"]["metrics"]
    audits = {name: account_audit(result[name]) for name in ("strategy", "baseline")}
    if not all(item["passed"] for item in audits.values()):
        raise ValueError(f"{case['id']}: account ledger audit failed: {audits}")
    ic = result["diagnostics"]["ic_summary"].set_index("factor").loc["score"]
    coverage = result["diagnostics"]["label_coverage"]
    orders = result["strategy"]["orders"]
    return {
        **case, "status": "ok", "start": meta["actual_start"], "end": meta["actual_end"],
        "stocks": len(meta["codes"]), "sessions": len(result["comparison"]),
        "rebalance_every": meta["portfolio"]["rebalance_every"], "top_n": meta["portfolio"]["top_n"],
        "commission": meta["portfolio"]["commission"], "sell_tax": meta["portfolio"]["sell_tax"],
        "slippage": meta["portfolio"]["slippage"],
        "strategy_return": strategy["total_return"], "baseline_return": baseline["total_return"],
        "return_difference": result["comparison_metrics"]["total_return_difference"],
        "annual_return": strategy["annual_return"], "max_drawdown": strategy["max_drawdown"],
        "baseline_max_drawdown": baseline["max_drawdown"], "sharpe_zero_rf": strategy["sharpe_zero_rf"],
        "gross_turnover": strategy["gross_turnover"], "commission_and_tax": strategy["commission_and_tax"],
        "slippage_cost": strategy["slippage_cost"],
        "strategy_stale_days": strategy["stale_valuation_days"],
        "baseline_stale_days": baseline["stale_valuation_days"],
        "blocked_orders": int(orders.status.ne("Completed").sum()),
        "score_ic_mean": float(ic["mean"]), "score_ic_periods": int(ic["count"]),
        "label_coverage": float(coverage.labeled.sum() / coverage.candidates.sum()) if len(coverage) else None,
        "account_audit_passed": True, "account_audits": audits,
    }


def run_price_factor_study(
    prices, factors=FactorConfig(), config=PortfolioConfig(start="2024-01-01"),
    *, full_sensitivity=True, indices=None, progress=None,
):
    factors.validate()
    prices, data_audit = audit_inputs(prices, config)
    config = replace(config, end=data_audit["common_end"])
    plan = _scenario_plan(prices, config, full_sensitivity)
    protocol = {
        "factor_windows": asdict(factors), "portfolio": asdict(config), "variants": VARIANTS,
        "common_eligibility_factors": list(FACTOR_NAMES), "experiments": plan,
        "cost_policy": "zero/base/2x all configured rates; sensitivity scenarios, not historical fee schedules",
        "time_policy": "Independent calendar blocks with prior history for warmup; no fitting or OOS claim.",
    }
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode("utf-8")).hexdigest()
    results, rows, curves, controls, index_rows = {}, [], [], {}, []
    for number, case in enumerate(plan, 1):
        if progress:
            progress(number, len(plan), case)
        inputs = {code: frame for code, frame in prices.items() if code != case["excluded_code"]}
        changes = {name: case[name] for name in ("start", "end", "rebalance_every", "top_n", "min_universe") if name in case}
        multiplier = case["cost_multiplier"]
        cfg = replace(config, **changes, commission=config.commission * multiplier,
                      sell_tax=config.sell_tax * multiplier, slippage=config.slippage * multiplier)
        try:
            result = run_validation(inputs, variant_config(case["variant"], factors), cfg,
                                    eligibility_factors=FACTOR_NAMES)
        except ValueError as exc:
            # Short calendar blocks may legitimately have no fully warmed signal.
            if case["family"] != "time_block" or not any(
                text in str(exc) for text in ("No date has enough", "At least two sessions", "no history")
            ):
                raise
            rows.append({**case, "status": "unavailable", "error": str(exc)})
            continue
        row = _summary_row(case, result)
        control_key = (tuple(inputs), tuple(sorted(asdict(cfg).items())))
        candidates = result["selections"][["date", "code"]].sort_values(["date", "code"]).reset_index(drop=True)
        if control_key in controls:
            control_curve, control_candidates = controls[control_key]
            pd.testing.assert_frame_equal(control_curve, result["baseline"]["equity"])
            pd.testing.assert_frame_equal(control_candidates, candidates)
        else:
            controls[control_key] = (result["baseline"]["equity"], candidates)
        rows.append(row)
        curve = result["comparison"].copy()
        curve["case_id"] = case["id"]
        curves.append(curve)
        if case["family"] == "primary":
            result["account_audits"] = row["account_audits"]
            results[case["variant"]] = result
            for key, source in (indices or {}).items():
                reference = compare_index(result["strategy"]["equity"], source["history"])
                result.setdefault("market_benchmarks", {})[key] = {
                    **reference, "provenance": source.get("provenance", {}),
                }
                index_rows.append({
                    "variant": case["variant"], "index": key, "status": reference["status"],
                    "return_difference": (reference.get("metrics") or {}).get("total_return_difference"),
                    "index_return": (reference.get("metrics") or {}).get("total_return"),
                    "coverage": reference["coverage"],
                })
                data_audit.setdefault("index_calendar_checks", {})[key] = {
                    "status": reference["status"], **reference["coverage"],
                }

    # Independent label horizons use disjoint holding windows within each horizon.
    horizon_details, horizon_rows = {}, []
    for variant, primary in results.items():
        cfg = variant_config(variant, factors)
        panel = factor_panel(prices, cfg, eligibility_factors=FACTOR_NAMES)
        calendar = pd.DatetimeIndex(primary["comparison"].date)
        for horizon in (5, 10, 20):
            diagnostic = factor_diagnostics(prices, panel, calendar[::horizon], horizon, config.block_one_price)
            summary = diagnostic["ic_summary"].set_index("factor").loc["score"]
            groups = diagnostic["groups"]
            means = groups.groupby("group").forward_return.mean()
            coverage = diagnostic["label_coverage"]
            horizon_rows.append({
                "variant": variant, "horizon": horizon, "score_ic_mean": summary["mean"],
                "score_ic_periods": int(summary["count"]),
                "group_1_mean": means.get(1, np.nan), "group_2_mean": means.get(2, np.nan),
                "group_3_mean": means.get(3, np.nan),
                "high_minus_low_gross": means.get(3, np.nan) - means.get(1, np.nan),
                "labeled": int(coverage.labeled.sum()), "candidates": int(coverage.candidates.sum()),
            })
            horizon_details[f"{variant}_{horizon}"] = diagnostic

    summary = pd.DataFrame(rows)
    primary = summary[summary.family == "primary"]
    quality_issues = [
        "Fixed current cache universe: selection/survivorship bias; no full-market or independent out-of-sample claim.",
        "Small samples, reused historical data, many related experiments: no significance or winning-model claim.",
        "Adjusted fractional units and approximate tradability; no verified historical limits, delistings or capacity.",
        "Missing historical constituent and financial point-in-time data; index prices exclude reinvested dividends.",
        "Time blocks restart with cash; do not concatenate them into a claimed tradable OOS account.",
        "No final liquidation; costs and returns exclude future closing trades.",
    ]
    gaps = int(data_audit["coverage"].internal_missing_sessions.sum())
    if gaps:
        quality_issues.append(f"{gaps} internal missing stock-session bars are unverified; no fabricated fills.")
    stale = bool((primary.strategy_stale_days > 0).any() or (primary.baseline_stale_days > 0).any())
    if stale:
        quality_issues.append("Primary accounts use stale held-stock prices on some days: performance is provisional.")
    calendar_checks = data_audit.get("index_calendar_checks", {})
    calendar_status = (
        "not_checked" if not calendar_checks else
        "matched_saved_indices" if all(item["status"] == "ok" for item in calendar_checks.values())
        else "mismatch"
    )
    if calendar_status != "matched_saved_indices":
        quality_issues.append(f"Stock calendar cross-check against saved indices: {calendar_status}.")
    return {
        "metadata": {
            "schema_version": 1, "study": "price_factor_robustness", "protocol_hash": protocol_hash,
            "status": "exploratory_only", "efficacy_established": False,
            "experiments_planned": len(plan), "experiments_completed": int(summary.status.eq("ok").sum()),
            "account_audits_passed": True, "matched_cohort_checks_passed": True,
            "data_quality": "unverified_gaps" if gaps or stale else "observed_bars_complete_not_market_verified",
            "market_calendar_status": calendar_status,
            "warnings": quality_issues,
        },
        "protocol": protocol, "data_audit": data_audit,
        # Python float records survive JSON round trips without DataFrame decimal rounding.
        "input_snapshot": {
            code: frame.reset_index().assign(date=frame.index.strftime("%Y-%m-%d")).to_dict("records")
            for code, frame in prices.items()
        },
        "summary": summary, "scenario_curves": pd.concat(curves, ignore_index=True),
        "primary_reports": results, "horizon_summary": pd.DataFrame(horizon_rows),
        "horizon_diagnostics": horizon_details, "index_summary": pd.DataFrame(index_rows),
    }


def study_markdown(study):
    meta, audit = study["metadata"], study["data_audit"]
    summary = study["summary"]

    def pct(value):
        return "N/A" if pd.isna(value) else f"{value * 100:.2f}%"

    def pp(value):
        return "N/A" if pd.isna(value) else f"{value * 100:+.2f}"

    primary = summary[summary.family.eq("primary")]
    lines = [
        "# 价格因子组合验证报告", "",
        "**结论级别：探索性验证，未证明策略具有稳定超额收益。**",
        "会计与实现检查通过不等于策略有效；所有实验均保留，没有自动挑选收益最高的配置。", "",
        "## 数据与协议", "",
        f"- 实际主区间：{primary.start.iloc[0]} 至 {primary.end.iloc[0]}。",
        f"- 股票数：{int(primary.stocks.iloc[0])}；计划实验 {meta['experiments_planned']} 项，完成 {meta['experiments_completed']} 项。",
        f"- 共同截止日：{audit['common_end']}；为避免旧价延续，已截掉不一致的行情尾段。",
        f"- 内部缺失日线：{int(audit['coverage'].internal_missing_sessions.sum())} 条；停牌与数据遗漏原因未核实。",
        f"- 股票日历与保存指数快照的交叉检查：`{meta['market_calendar_status']}`；未联网补数。",
        f"- 使用数据指纹：`{audit['used_fingerprint']}`。",
        f"- 实验协议指纹：`{meta['protocol_hash']}`。",
        "- 全部因子变体要求同样的三项因子数据齐备，保持同一候选集合、开始日期和同池等权对照。",
        "- 没有参数寻优；年度区间独立从现金开始，允许使用区间之前的历史预热，不称为独立样本外。",
        "- 所有主实验均核对逐日现金、持仓市值、费用及次日成交，误差超限会停止报告。",
        "", "## 主实验", "",
        "| 组合 | 净收益 | 同池等权 | 收益差(百分点) | 最大回撤 | 双边换手 | 缺价估值日 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples():
        lines.append(
            f"| {VARIANT_LABELS[row.variant]} | {pct(row.strategy_return)} | {pct(row.baseline_return)} | "
            f"{pp(row.return_difference)} | {pct(row.max_drawdown)} | {row.gross_turnover:.2f} | "
            f"{row.strategy_stale_days}/{row.baseline_stale_days} |"
        )
    lines += ["", "收益差为组合减同池等权，不是相对沪深300，也不是风险调整alpha；收益已扣设定费用，期末持仓未清算。",
              "", "## 时间稳定性", "",
              "| 组合 | 区间 | 净收益 | 同池等权 | 收益差(百分点) |", "|---|---|---:|---:|---:|"]
    for row in summary[(summary.family == "time_block") & (summary.status == "ok")].itertuples():
        lines.append(f"| {VARIANT_LABELS[row.variant]} | {row.start} 至 {row.end} | {pct(row.strategy_return)} | "
                     f"{pct(row.baseline_return)} | {pp(row.return_difference)} |")
    lines += ["", "## 费用压力", "",
              "保持主实验持仓数与调仓频率；2倍情景将佣金、额外卖出费与滑点同时加倍，不代表真实历史费率。",
              "", "| 组合 | 零费用收益 | 基准费用收益 | 2倍费用收益 |", "|---|---:|---:|---:|"]
    for row in primary.itertuples():
        group = summary[
            summary.variant.eq(row.variant) & summary.family.eq("cost_frequency")
            & summary.rebalance_every.eq(row.rebalance_every)
        ].set_index("cost")
        if {"zero", "stress_2x"} <= set(group.index):
            lines.append(f"| {VARIANT_LABELS[row.variant]} | {pct(group.loc['zero', 'strategy_return'])} | "
                         f"{pct(row.strategy_return)} | {pct(group.loc['stress_2x', 'strategy_return'])} |")
    lines += ["", "## 持仓、调仓与股票池敏感性", "",
              "下表为全部预设实验的收益差范围，不把最高值当作最优参数；不同实验并不独立。",
              "", "| 组合 | 检验 | 实验数 | 收益差最小/最大(百分点) |", "|---|---|---:|---:|"]
    for family, label in [("holding_count", "持仓数"), ("cost_frequency", "调仓与费用"), ("leave_one_out", "逐只剔除")]:
        for variant, group in summary[summary.family.eq(family) & summary.status.eq("ok")].groupby("variant"):
            lines.append(f"| {VARIANT_LABELS[variant]} | {label} | {len(group)} | "
                         f"{pp(group.return_difference.min())} / {pp(group.return_difference.max())} |")
    lines += ["", "## 因子预测诊断", "",
              "5/10/20日开盘到开盘毛收益标签；每个期限单独使用不重叠持有窗口。分组收益不是可交易净值。",
              "IC仅描述此样本相关性，未作多重检验校正，不据此宣布统计显著。",
              "", "| 组合 | 期限 | 平均RankIC | 有效期数 | 高分减低分毛收益 | 标签覆盖 |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in study["horizon_summary"].itertuples():
        lines.append(f"| {VARIANT_LABELS[row.variant]} | {row.horizon} | {row.score_ic_mean:.4f} | "
                     f"{row.score_ic_periods} | {pct(row.high_minus_low_gross)} | {row.labeled}/{row.candidates} |")
    if not study["index_summary"].empty:
        lines += ["", "## 市场参照", "", "沪深300与中证500为无交易成本、无股息再投资的价格指数；仍以同池等权检验选股增益。",
                  "", "| 组合 | 指数 | 状态 | 指数收益 | 组合减指数(百分点) |", "|---|---|---|---:|---:|"]
        for row in study["index_summary"].itertuples():
            label = {"csi300": "沪深300", "csi500": "中证500"}.get(row.index, row.index)
            lines.append(f"| {VARIANT_LABELS[row.variant]} | {label} | {row.status} | "
                         f"{pct(row.index_return)} | {pp(row.return_difference)} |")
    for key, error in study.get("index_load_errors", {}).items():
        lines.append(f"\n- 指数快照未加载 `{key}`：{error}")
    lines += ["", "## 不能据此得出的结论", "",
              "- 当前固定小股票池存在样本选择和幸存者偏差，不是全市场检验。",
              "- 时间切分使用已经查看过的历史；没有独立未见数据或未来模拟盘证据。",
              "- 缺价日仍可能造成估值滞后，不能因为会计对账通过就认为收益和回撤已无偏。",
              "- 成交仍使用复权小数份额和日线近似，未验证容量、真实涨跌停、退市与完整历史费率。",
              "- 多个情景来自相同股票与时期；不能把情景胜率当作未来获胜概率。",
              "", "下一步应补齐可追溯的历史股票池与缺失行情，再冻结研究方案，积累真正未参与开发的验证数据。", ""]
    return "\n".join(lines)
