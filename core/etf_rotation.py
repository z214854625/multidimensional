"""Causal sector ETF rotation and three matched research accounts."""

from dataclasses import asdict, dataclass, replace
import hashlib
from itertools import combinations
import json
import math

import numpy as np
import pandas as pd

from core.factors import FactorConfig, factor_panel
from core.market_benchmarks import BENCHMARKS, compare_index
from core.portfolio_backtest import PortfolioConfig, _run_engine
from core.price_factor_validation import account_audit, audit_inputs
from core.research_data import price_fingerprint


@dataclass(frozen=True)
class CorrelationConfig:
    window: int = 120
    min_observations: int = 90
    max_correlation: float = 0.60

    def validate(self):
        if not isinstance(self.window, int) or not isinstance(self.min_observations, int):
            raise ValueError("Correlation windows must be integers.")
        if not 3 <= self.min_observations <= self.window:
            raise ValueError("Require 3 <= minimum pair observations <= correlation window.")
        if not math.isfinite(self.max_correlation) or not -1 <= self.max_correlation <= 1:
            raise ValueError("Correlation ceiling must be finite and within [-1, 1].")


ACCOUNT_LABELS = {
    "strategy": "低相关ETF轮动", "price_only": "仅价格因子", "baseline": "同池等权",
}
PAIR_COLUMNS = ["date", "window", "left", "right", "observations", "correlation", "down_observations", "down_correlation"]


def return_history(prices):
    closes = pd.concat({
        code: frame.close.where(frame.volume > 0) for code, frame in prices.items()
    }, axis=1, sort=True).sort_index()
    return closes.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)


def correlation_at(returns, date, config):
    config.validate()
    sample = returns.loc[:date].tail(config.window)
    present = sample.notna().astype(int)
    counts = present.T.dot(present)
    correlation = sample.corr(min_periods=config.min_observations)
    return correlation, counts, sample


def choose_diversified(candidates, correlation, counts, config, portfolio):
    """Score-ordered greedy allocation. Unknown correlations never count as zero."""
    chosen, rows = [], []
    weight = min((1 - portfolio.cash_reserve) / portfolio.top_n, portfolio.max_weight)
    for rank, row in enumerate(candidates.itertuples(index=False), 1):
        code = row.code
        comparisons = [(other, correlation.loc[code, other], int(counts.loc[code, other])) for other in chosen]
        valid = all(n >= config.min_observations and pd.notna(value) for _, value, n in comparisons)
        peak = max((value for _, value, _ in comparisons), default=np.nan)
        if len(chosen) >= portfolio.top_n:
            reason = "top_n_filled"
        elif not valid:
            reason = "insufficient_pair_history"
        elif comparisons and peak > config.max_correlation + 1e-12:
            reason = "correlation_above_ceiling"
        else:
            reason = "selected"
            chosen.append(code)
        rows.append({
            **row._asdict(), "rank": rank, "selected": reason == "selected", "reason": reason,
            "max_correlation_to_prior_picks": peak,
            "min_pair_observations": min((n for _, _, n in comparisons), default=None),
            "target_weight": weight if reason == "selected" else 0.0,
        })
    return {code: weight for code in chosen}, pd.DataFrame(rows)


def _pair_diagnostics(returns, date, windows, selection_config):
    rows = []
    for window in windows:
        minimum = (selection_config.min_observations if window == selection_config.window
                   else max(3, math.ceil(window * 0.75)))
        matrix, counts, sample = correlation_at(returns, date, CorrelationConfig(window, minimum))
        # Down-market diagnostic: only dates with all pool returns observed.
        down = sample[sample.notna().all(axis=1) & (sample.mean(axis=1) < 0)]
        down_matrix = down.corr(min_periods=10)
        down_counts = down.notna().astype(int).T.dot(down.notna().astype(int))
        for left, right in combinations(returns.columns, 2):
            rows.append({
                "date": date, "window": window, "left": left, "right": right,
                "observations": int(counts.loc[left, right]), "correlation": matrix.loc[left, right],
                "down_observations": int(down_counts.loc[left, right]),
                "down_correlation": down_matrix.loc[left, right],
            })
    return rows


def _prepare_rotation(prices, factors, config, correlation):
    factors.validate()
    config.validate()
    correlation.validate()
    prices, data_audit = audit_inputs(prices, config)
    if len(prices) < config.min_universe:
        raise ValueError(f"Need at least {config.min_universe} ETFs.")
    panel = factor_panel(prices, factors)
    panel["factor_eligible"] = panel.eligible
    returns = return_history(prices)
    # Individual coverage must be matched across all three accounts. Pairwise
    # intersections may still be insufficient and are checked when selecting.
    counts = returns.rolling(correlation.window, min_periods=1).count()
    std = returns.rolling(correlation.window, min_periods=correlation.min_observations).std()
    history_ok = ((counts >= correlation.min_observations) & (std > 0)).rename_axis("date").reset_index().melt(
        id_vars="date", var_name="code", value_name="correlation_history_ok",
    )
    panel = panel.merge(history_ok, on=["date", "code"], validate="one_to_one")
    panel["eligible"] &= panel.correlation_history_ok
    calendar = pd.DatetimeIndex(returns.index)
    if config.start:
        calendar = calendar[calendar >= pd.Timestamp(config.start)]
    eligible_counts = panel[panel.eligible].groupby("date").size()
    ready = calendar.intersection(eligible_counts[eligible_counts >= config.min_universe].index)
    calendar = calendar[calendar >= ready[0]] if len(ready) else calendar[:0]
    return prices, panel, returns, calendar, data_audit


def _history_coverage(prices, panel, returns, calendar, config, correlation):
    def first_date(dates):
        return str(dates.min().date()) if len(dates) else None

    eligible_counts = panel[panel.eligible].groupby("date").size()
    requested_calendar = returns.index
    if config.start:
        requested_calendar = requested_calendar[requested_calendar >= pd.Timestamp(config.start)]
    actual_start = first_date(calendar)
    actual_end = str(calendar[-1].date()) if len(calendar) else None
    first_observed = first_date(requested_calendar)
    coverage = []
    for code, frame in prices.items():
        rows = panel[panel.code == code]
        coverage.append({
            "code": code, "first_bar": str(frame.index[0].date()),
            "last_bar": str(frame.index[-1].date()),
            "first_factor_eligible": first_date(rows.loc[rows.factor_eligible, "date"]),
            "first_correlation_eligible": first_date(rows.loc[rows.correlation_history_ok, "date"]),
            "first_eligible": first_date(rows.loc[rows.eligible, "date"]),
        })
    alternatives = []
    for top_n in range(1, len(prices) + 1):
        minimum = max(3, top_n)
        ready = requested_calendar.intersection(eligible_counts[eligible_counts >= minimum].index)
        first = ready[0] if len(ready) else None
        sessions = int((requested_calendar >= first).sum()) if first is not None else 0
        alternatives.append({
            "top_n": top_n, "min_universe": minimum,
            "earliest_start": str(first.date()) if sessions >= 2 else None,
        })
    # A non-observed requested day (e.g. a holiday) alone is not a warmup delay.
    # This uses the supplied observation calendar, not a certified exchange calendar.
    start_limited = bool(actual_start and first_observed and actual_start > first_observed)
    end_limited = bool(actual_end and config.end and actual_end < config.end)
    return {
        "requested_start": config.start, "requested_end": config.end,
        "actual_start": actual_start, "actual_end": actual_end,
        "first_requested_observation": first_observed, "sessions": len(calendar),
        "min_universe": config.min_universe, "target_holdings": config.top_n,
        "correlation_window": correlation.window, "min_observations": correlation.min_observations,
        "start_limited": start_limited, "end_limited": end_limited,
        "needs_confirmation": start_limited or end_limited,
        "runnable": len(calendar) >= 2,
        "etfs": pd.DataFrame(coverage), "holding_start_dates": pd.DataFrame(alternatives),
    }


def inspect_etf_coverage(prices, factors=FactorConfig(),
                         config=PortfolioConfig(sell_tax=0, max_weight=0.4),
                         correlation=CorrelationConfig()):
    """Inspect the exact execution eligibility without running any accounts."""
    prices, panel, returns, calendar, _ = _prepare_rotation(prices, factors, config, correlation)
    return _history_coverage(prices, panel, returns, calendar, config, correlation)


def run_etf_rotation(prices, factors=FactorConfig(), config=PortfolioConfig(sell_tax=0, max_weight=0.4),
                     correlation=CorrelationConfig(), *, indices=None):
    """No model fitting, full-period correlation selection, or implied OOS evidence."""
    prices, panel, returns, calendar, data_audit = _prepare_rotation(prices, factors, config, correlation)
    coverage = _history_coverage(prices, panel, returns, calendar, config, correlation)
    if not len(calendar):
        raise ValueError("No eligible ETF universe after factor/correlation warmup.")
    if len(calendar) < 2:
        raise ValueError("At least two ETF sessions after warmup are required.")
    config = replace(config, end=data_audit["common_end"])
    plans = {key: {} for key in ACCOUNT_LABELS}
    selections, schedule, pair_rows = [], [], []
    target_weight = min((1 - config.cash_reserve) / config.top_n, config.max_weight)
    for date in calendar[::config.rebalance_every]:
        candidates = panel[(panel.date == date) & panel.eligible].sort_values(
            ["score", "code"], ascending=[False, True],
        ).copy()
        matrix, pair_counts, _ = correlation_at(returns, date, correlation)
        pair_rows.extend(_pair_diagnostics(returns, date, sorted({60, 120, 250, correlation.window}), correlation))
        if len(candidates) < config.min_universe:
            # An explicit empty target attempts to exit next open in all accounts.
            for account in plans:
                plans[account][date] = {}
            schedule.append({
                "date": date, "eligible": len(candidates), "selected": 0,
                "target_cash": 1.0, "selected_max_correlation": np.nan,
                "status": "insufficient_universe_cash",
            })
            continue
        targets, ranking = choose_diversified(candidates, matrix, pair_counts, correlation, config)
        ranking["price_only_selected"] = ranking["rank"] <= config.top_n
        selections.append(ranking)
        plans["strategy"][date] = targets
        plans["price_only"][date] = dict.fromkeys(candidates.code.iloc[:config.top_n], target_weight)
        equal_weight = min((1 - config.cash_reserve) / len(candidates), config.max_weight)
        plans["baseline"][date] = dict.fromkeys(candidates.code, equal_weight)
        selected_pairs = [matrix.loc[a, b] for a, b in combinations(targets, 2)]
        schedule.append({
            "date": date, "eligible": len(candidates), "selected": len(targets),
            "target_cash": 1 - sum(targets.values()),
            "selected_max_correlation": max(selected_pairs, default=np.nan),
            "status": "signal_only_no_next_session" if date == calendar[-1] else "scheduled",
        })
    books = {key: _run_engine(prices, calendar, plan, config) for key, plan in plans.items()}
    audits = {key: account_audit(book) for key, book in books.items()}
    if not all(item["passed"] for item in audits.values()):
        raise ValueError(f"ETF account ledger audit failed: {audits}")
    comparison = pd.DataFrame({"date": calendar})
    summary, yearly = [], []
    baseline_return = books["baseline"]["metrics"]["total_return"]
    for key, book in books.items():
        curve = book["equity"]
        comparison = comparison.merge(
            curve[["date", "nav", "drawdown", "daily_return"]].rename(columns={
                name: f"{name}_{key}" for name in ("nav", "drawdown", "daily_return")
            }), on="date", validate="one_to_one",
        )
        summary.append({
            "account": key, **book["metrics"], "return_difference": book["metrics"]["total_return"] - baseline_return,
            "average_cash_weight": float((curve.cash / curve.equity).mean()),
            "blocked_orders": int(book["orders"].status.ne("Completed").sum()),
        })
        for year, group in curve.groupby(curve.date.dt.year):
            yearly.append({
                "year": int(year), "account": key, "sessions": len(group),
                "total_return": float((1 + group.daily_return).prod() - 1),
            })
    protocol = {
        "factors": asdict(factors), "portfolio": asdict(config), "correlation": asdict(correlation),
        "selection": "score_desc_code_asc_greedy_pairwise_ceiling",
        "unused_slots": "cash_no_redistribution", "insufficient_universe": "target_cash_all_accounts",
        "eligibility": "same_factor_and_individual_return_coverage_for_all_three_accounts",
        "signal_execution": "close_t_to_next_observed_open",
    }
    warnings = [
        "Fixed present-day sector ETF universe: selection/survivorship bias; not full-market or out-of-sample.",
        "Low past return correlation is a constraint, not a promise of future diversification or negative correlation.",
        "Provider-adjusted prices and fractional units; not executable lots or verified dividend/corporate-action accounting.",
        "Downloaded adjusted histories are not point-in-time vintages; later provider revisions can change past signals.",
        "The correlation ceiling applies to signal targets; blocked trades and price drift can violate actual exposure targets.",
        "Unused target slots stay in cash. Different market exposure may explain return and drawdown differences.",
        "Constant commission/slippage/extra-sell-fee scenarios; cash earns zero, terminal positions are not liquidated.",
        "Daily OHLCV approximates tradability; no spread, capacity, partial-fill, intraday limit, or verified status model.",
        "Data stops at the earliest ETF end date; internal missing bars are not filled for signals or correlations.",
        "Market price indices are references only; they exclude dividend reinvestment and portfolio trading costs.",
    ]
    if coverage["start_limited"]:
        warnings.append(
            f"Requested start {coverage['requested_start']}; first eligible research date "
            f"{coverage['actual_start']}. Earlier dates are excluded, not a cash-account history."
        )
    if data_audit["requested_end"] and data_audit["requested_end"] > config.end:
        warnings.append(f"Requested end {data_audit['requested_end']}; common ETF end is {config.end}.")
    references = {}
    for key, spec in BENCHMARKS.items():
        item = (indices or {}).get(key)
        reference = {**spec, "status": "unavailable", "metrics": None}
        if item is not None:
            reference.update(compare_index(books["strategy"]["equity"], item["history"]))
            reference["provenance"] = item.get("provenance", {})
        else:
            reference["error"] = "No verified market-index snapshot supplied."
        references[key] = reference
    return {
        "metadata": {
            "schema_version": 1, "study": "sector_etf_rotation", "codes": list(prices),
            "actual_start": str(calendar[0].date()), "actual_end": str(calendar[-1].date()),
            "fingerprint": price_fingerprint(prices), "protocol": protocol,
            "protocol_fingerprint": hashlib.sha256(json.dumps(protocol, sort_keys=True).encode("utf-8")).hexdigest(),
            "warnings": warnings, "efficacy_established": False,
        },
        **books, "comparison": comparison, "summary": pd.DataFrame(summary),
        "yearly": pd.DataFrame(yearly), "selections": pd.concat(selections, ignore_index=True),
        "schedule": pd.DataFrame(schedule), "correlations": pd.DataFrame(pair_rows, columns=PAIR_COLUMNS),
        "eligibility": panel[["date", "code", "eligible", "factor_eligible", "correlation_history_ok"]],
        "data_audit": data_audit, "history_coverage": coverage,
        "account_audits": audits, "market_benchmarks": references,
        # Python floats retain precision for independent offline account replay.
        "frozen_prices": {
            code: [{"date": str(date.date()), **row.to_dict()} for date, row in frame.iterrows()]
            for code, frame in prices.items()
        },
    }


def rotation_markdown(result):
    meta = result["metadata"]
    lines = [
        "# Sector ETF Rotation Research", "",
        f"Requested window: {result['data_audit']['requested_start']} to {result['data_audit']['requested_end']}.",
        f"Observed window: {meta['actual_start']} to {meta['actual_end']}.",
        f"Input fingerprint: `{meta['fingerprint']}`.",
        f"Protocol fingerprint: `{meta['protocol_fingerprint']}`.", "",
        "| Account | Net return | Difference vs equal weight (pp) | Max drawdown | Mean cash weight |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in result["summary"].itertuples():
        lines.append(
            f"| {row.account} | {row.total_return:.2%} | {row.return_difference * 100:+.2f} | "
            f"{row.max_drawdown:.2%} | {row.average_cash_weight:.2%} |"
        )
    strategy_return = result["strategy"]["metrics"]["total_return"]
    price_return = result["price_only"]["metrics"]["total_return"]
    lines.extend([
        "", f"Correlation-constrained minus price-only net return: {(strategy_return - price_return) * 100:+.2f} pp.",
        "This comparison does not establish that the constraint adds value.", "",
        "## Input Coverage", "",
        "| ETF | Sector | First bar | Last bar | Source |",
        "|---|---|---|---|---|",
    ])
    for row in result.get("cache_coverage", pd.DataFrame()).itertuples():
        lines.append(f"| {row.code} | {row.sector} | {row.first_date} | {row.last_date} | {row.source} |")
    history = result.get("history_coverage")
    if history is not None:
        lines.extend([
            "", "## Eligibility Coverage", "",
            f"At least {history['min_universe']} eligible ETFs are required to start.",
            f"Each ETF needs at least {history['min_observations']} valid returns within "
            f"{history['correlation_window']} observed sessions, plus valid price factors.",
            "First observations are data-coverage dates, not verified listing dates.", "",
            "| ETF | First bar | First valid price factors | First valid return history | First eligible |",
            "|---|---|---|---|---|",
        ])
        for row in history["etfs"].itertuples():
            lines.append(
                f"| {row.code} | {row.first_bar} | {row.first_factor_eligible} | "
                f"{row.first_correlation_eligible} | {row.first_eligible} |"
            )
    gaps = result["data_audit"]["coverage"]
    lines.extend([
        "", f"Internal missing observed-union sessions: {int(gaps.internal_missing_sessions.sum())}.",
        "The ETF-observed union is not an independently verified exchange trading calendar.",
        f"Account ledger audits passed: {all(a['passed'] for a in result['account_audits'].values())}.", "",
        "## Market References", "",
    ])
    for key, reference in result["market_benchmarks"].items():
        if reference["status"] == "ok":
            lines.append(f"- {key}: {reference['metrics']['total_return']:.2%} price-index return on matched dates.")
        else:
            lines.append(f"- {key}: unavailable. {reference.get('error', 'No verified data.')}")
    lines.extend(["", "## Protocol", "", "```json", json.dumps(meta["protocol"], indent=2), "```", "",
                  "## Limitations", ""])
    lines.extend(f"- {warning}" for warning in meta["warnings"])
    lines.extend(["", "**This is an exploratory research result, not evidence of stable excess return.**", ""])
    return "\n".join(lines)
