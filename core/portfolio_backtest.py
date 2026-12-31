"""Long-only adjusted-unit portfolio research using Backtrader execution."""

from dataclasses import asdict, dataclass
import json
import math
import platform

import backtrader as bt
import numpy as np
import pandas as pd

from core.factors import FactorConfig, factor_diagnostics, factor_panel
from core.research_data import normalize_prices, price_fingerprint


@dataclass(frozen=True)
class PortfolioConfig:
    start: str | None = None
    end: str | None = None
    initial_cash: float = 1_000_000.0
    top_n: int = 3
    rebalance_every: int = 20
    min_universe: int = 3
    cash_reserve: float = 0.02
    max_weight: float = 1.0
    commission: float = 0.0003
    sell_tax: float = 0.0005
    slippage: float = 0.001
    block_one_price: bool = True

    def validate(self):
        for name in ("top_n", "rebalance_every", "min_universe"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.min_universe < max(3, self.top_n):
            raise ValueError("Minimum universe must be >= 3 and >= Top N.")
        for name in ("initial_cash", "cash_reserve", "max_weight", "commission", "sell_tax", "slippage"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite.")
        if self.initial_cash <= 0 or not 0 <= self.cash_reserve < 1 or not 0 < self.max_weight <= 1:
            raise ValueError("Invalid cash, reserve, or weight cap.")
        if any(not 0 <= getattr(self, k) < 0.1 for k in ("commission", "sell_tax", "slippage")):
            raise ValueError("Cost rates must be in [0, 0.1).")
        if self.start and self.end and pd.Timestamp(self.start) > pd.Timestamp(self.end):
            raise ValueError("Start date is after end date.")


class _ResearchFeed(bt.feeds.PandasData):
    lines = ("tradable", "observed")
    params = (("tradable", -1), ("observed", -1))


class _Costs(bt.CommInfoBase):
    params = (
        ("commission", 0.0), ("sell_tax", 0.0), ("stocklike", True),
        ("commtype", bt.CommInfoBase.COMM_PERC), ("percabs", True),
    )

    def _getcommission(self, size, price, pseudoexec):
        return abs(size) * price * (self.p.commission + (self.p.sell_tax if size < 0 else 0))


ORDER_COLUMNS = [
    "signal_date", "date", "code", "side", "status", "reason", "units",
    "price", "notional", "commission", "slippage_cost",
]
HOLDING_COLUMNS = ["date", "code", "units", "close", "value", "weight", "observed"]


class _PortfolioStrategy(bt.Strategy):
    params = (("plans", None), ("config", None))

    def __init__(self):
        self.pending_plan = None
        self.equity_rows, self.order_rows, self.holding_rows = [], [], []
        self.daily_notional = self.daily_commission = self.daily_slippage = 0.0
        self.previous_equity = self.p.config.initial_cash

    def prenext_open(self):
        self.next_open()

    def nextstart_open(self):
        self.next_open()

    def next_open(self):
        if self.pending_plan is None:
            return
        signal_date, targets = self.pending_plan
        self.pending_plan = None
        cfg = self.p.config
        date = pd.Timestamp(self.datas[0].datetime.date(0))
        cash = self.broker.getcash()
        opening_equity = cash + sum(
            self.getposition(data).size * data.open[0] for data in self.datas
        )
        sells, buys = [], []
        for data in self.datas:
            size = self.getposition(data).size
            target = targets.get(data._name, 0.0) * opening_equity / data.open[0]
            delta = target - size
            if abs(delta * data.open[0]) < opening_equity * 1e-10:
                continue
            if not data.tradable[0]:
                self.order_rows.append({
                    "signal_date": signal_date, "date": date, "code": data._name,
                    "side": "buy" if delta > 0 else "sell", "status": "Blocked",
                    "reason": "missing_bar_zero_volume_or_one_price", "units": abs(delta),
                    "price": np.nan, "notional": 0.0, "commission": 0.0, "slippage_cost": 0.0,
                })
                continue
            (buys if delta > 0 else sells).append((data, delta))
        # Opening prices size previously fixed weights; no current close is read.
        for data, delta in sells:
            proceeds = -delta * data.open[0] * (1 - cfg.slippage)
            cash += proceeds * (1 - cfg.commission - cfg.sell_tax)
            order = self.sell(data=data, size=-delta)
            order.addinfo(signal_date=signal_date, open_price=data.open[0])
        required = sum(delta * data.open[0] * (1 + cfg.slippage) * (1 + cfg.commission) for data, delta in buys)
        # Frozen holdings cannot fund new buys; scale all buy orders together.
        budget = max(0.0, cash - opening_equity * cfg.cash_reserve)
        scale = min(1.0, budget / required) if required else 0.0
        for data, delta in buys:
            quantity = delta * scale * (1 - 1e-12)
            if quantity <= 0:
                self.order_rows.append({
                    "signal_date": signal_date, "date": date, "code": data._name,
                    "side": "buy", "status": "Blocked", "reason": "insufficient_cash",
                    "units": delta, "price": np.nan, "notional": 0.0,
                    "commission": 0.0, "slippage_cost": 0.0,
                })
                continue
            order = self.buy(data=data, size=quantity)
            order.addinfo(signal_date=signal_date, open_price=data.open[0])

    def notify_order(self, order):
        if order.status in (order.Submitted, order.Accepted):
            return
        executed = order.status == order.Completed
        units = abs(order.executed.size) if executed else abs(order.created.size)
        price = order.executed.price if executed else np.nan
        notional = units * price if executed else 0.0
        fee = order.executed.comm if executed else 0.0
        slip = units * abs(price - order.info.open_price) if executed else 0.0
        self.daily_notional += notional
        self.daily_commission += fee
        self.daily_slippage += slip
        self.order_rows.append({
            "signal_date": order.info.signal_date,
            "date": pd.Timestamp(order.data.datetime.date(0)),
            "code": order.data._name, "side": "buy" if order.isbuy() else "sell",
            "status": order.getstatusname(), "reason": "" if executed else order.getstatusname(),
            "units": units, "price": price, "notional": notional,
            "commission": fee, "slippage_cost": slip,
        })

    def next(self):
        date = pd.Timestamp(self.datas[0].datetime.date(0))
        equity = self.broker.getvalue()
        stale = 0
        for data in self.datas:
            size = self.getposition(data).size
            if abs(size) <= 1e-14:
                continue
            value = size * data.close[0]
            observed = bool(data.observed[0])
            stale += int(not observed)
            self.holding_rows.append({
                "date": date, "code": data._name, "units": size,
                "close": data.close[0], "value": value,
                "weight": value / equity, "observed": observed,
            })
        self.equity_rows.append({
            "date": date, "equity": equity, "cash": self.broker.getcash(),
            "turnover": self.daily_notional / self.previous_equity,
            "commission": self.daily_commission, "slippage_cost": self.daily_slippage,
            "stale_positions": stale,
        })
        self.previous_equity = equity
        self.daily_notional = self.daily_commission = self.daily_slippage = 0.0
        if date in self.p.plans:
            self.pending_plan = (date, self.p.plans[date])


def _run_engine(prices, calendar, plans, config):
    cerebro = bt.Cerebro(stdstats=False, cheat_on_open=True)
    cerebro.broker.setcash(config.initial_cash)
    cerebro.broker.addcommissioninfo(_Costs(commission=config.commission, sell_tax=config.sell_tax))
    cerebro.broker.set_slippage_perc(config.slippage, slip_open=True, slip_match=True, slip_out=True)
    for code, source in prices.items():
        # Only valuation carries a past close. A fabricated bar is never tradable.
        history = source.reindex(source.index.union(calendar)).sort_index()
        past_close = history.close.ffill().reindex(calendar).fillna(1.0)
        frame = source.reindex(calendar).copy()
        frame["observed"] = frame.close.notna().astype(float)
        tradable = frame.open.notna() & (frame.volume > 0)
        if config.block_one_price:
            tradable &= frame.high > frame.low
        frame["tradable"] = tradable.astype(float)
        for column in ("open", "high", "low", "close"):
            frame[column] = frame[column].fillna(past_close)
        frame["volume"] = frame.volume.fillna(0.0)
        cerebro.adddata(_ResearchFeed(dataname=frame), name=code)
    cerebro.addstrategy(_PortfolioStrategy, plans=plans, config=config)
    strategy = cerebro.run()[0]
    curve = pd.DataFrame(strategy.equity_rows)
    curve["daily_return"] = curve.equity.pct_change(fill_method=None).fillna(0.0)
    curve["nav"] = curve.equity / config.initial_cash
    curve["drawdown"] = curve.equity / curve.equity.cummax().clip(lower=config.initial_cash) - 1
    return {
        "equity": curve,
        "orders": pd.DataFrame(strategy.order_rows, columns=ORDER_COLUMNS),
        "holdings": pd.DataFrame(strategy.holding_rows, columns=HOLDING_COLUMNS),
        "metrics": performance_metrics(curve, config.initial_cash),
    }


def performance_metrics(curve, initial_cash):
    returns = curve.daily_return.iloc[1:]
    total = float(curve.equity.iloc[-1] / initial_cash - 1)
    annual = (1 + total) ** (252 / len(returns)) - 1 if len(returns) else None
    std = returns.std(ddof=1)
    sharpe = float(returns.mean() / std * np.sqrt(252)) if pd.notna(std) and std > 0 else None
    return {
        "initial_cash": initial_cash, "final_equity": float(curve.equity.iloc[-1]),
        "total_return": total, "annual_return": annual,
        "max_drawdown": float(curve.drawdown.min()), "sharpe_zero_rf": sharpe,
        "gross_turnover": float(curve.turnover.sum()),
        "commission_and_tax": float(curve.commission.sum()),
        "slippage_cost": float(curve.slippage_cost.sum()),
        "stale_valuation_days": int((curve.stale_positions > 0).sum()),
    }


def run_validation(prices, factors=FactorConfig(), config=PortfolioConfig(), *, eligibility_factors=None):
    config.validate()
    factors.validate()
    prices = normalize_prices(prices)
    if len(prices) < config.min_universe:
        raise ValueError(f"Need at least {config.min_universe} stocks; got {len(prices)}.")
    # Do not compute diagnostic labels using data beyond the requested end.
    if config.end:
        prices = {code: frame.loc[:config.end] for code, frame in prices.items()}
        if any(frame.empty for frame in prices.values()):
            raise ValueError("Some stocks have no history on or before the end date.")
    panel = factor_panel(prices, factors, eligibility_factors=eligibility_factors)
    calendar = pd.DatetimeIndex(sorted(panel.date.unique()))
    if config.start:
        calendar = calendar[calendar >= pd.Timestamp(config.start)]
    eligible_counts = panel[panel.eligible].groupby("date").size()
    ready = calendar.intersection(eligible_counts[eligible_counts >= config.min_universe].index)
    if len(ready) == 0:
        raise ValueError("No date has enough eligible stocks after factor warmup.")
    calendar = calendar[calendar >= ready[0]]
    if len(calendar) < 2:
        raise ValueError("At least two sessions after factor warmup are required.")
    signal_dates = calendar[::config.rebalance_every]
    plans, baseline_plans, selections, schedule = {}, {}, [], []
    for date in signal_dates:
        candidates = panel[(panel.date == date) & panel.eligible].sort_values(
            ["score", "code"], ascending=[False, True]
        ).copy()
        if len(candidates) < config.min_universe:
            schedule.append({"date": date, "eligible": len(candidates), "status": "Skipped: insufficient universe"})
            continue
        candidates["rank"] = np.arange(1, len(candidates) + 1)
        candidates["selected"] = candidates["rank"] <= config.top_n
        weight = min((1 - config.cash_reserve) / config.top_n, config.max_weight)
        candidates["target_weight"] = np.where(candidates.selected, weight, 0.0)
        selections.append(candidates)
        plans[date] = candidates[candidates.selected].set_index("code").target_weight.to_dict()
        baseline_weight = min((1 - config.cash_reserve) / len(candidates), config.max_weight)
        baseline_plans[date] = dict.fromkeys(candidates.code, baseline_weight)
        schedule.append({
            "date": date, "eligible": len(candidates),
            "status": "Signal only: no next session" if date == calendar[-1] else "Scheduled",
        })
    strategy = _run_engine(prices, calendar, plans, config)
    baseline = _run_engine(prices, calendar, baseline_plans, config)
    comparison = strategy["equity"][["date", "nav", "daily_return", "drawdown"]].merge(
        baseline["equity"][["date", "nav", "daily_return", "drawdown"]],
        on="date", suffixes=("_strategy", "_baseline"), validate="one_to_one",
    )
    comparison["relative_nav"] = comparison.nav_strategy / comparison.nav_baseline
    comparison["excess_daily_return"] = comparison.daily_return_strategy - comparison.daily_return_baseline
    active_std = comparison.excess_daily_return.iloc[1:].std(ddof=1)
    comparison_metrics = {
        "total_return_difference": strategy["metrics"]["total_return"] - baseline["metrics"]["total_return"],
        "relative_total_return": float(comparison.relative_nav.iloc[-1] - 1),
        "information_ratio": (
            float(comparison.excess_daily_return.iloc[1:].mean() / active_std * np.sqrt(252))
            if pd.notna(active_std) and active_std > 0 else None
        ),
    }
    yearly = []
    for year, group in comparison.groupby(comparison.date.dt.year):
        sr = float((1 + group.daily_return_strategy).prod() - 1)
        br = float((1 + group.daily_return_baseline).prod() - 1)
        yearly.append({"year": int(year), "sessions": len(group), "strategy_return": sr, "baseline_return": br,
                       "return_difference": sr - br})
    warnings = [
        "Fixed, user-selected cache universe: selection/survivorship bias; NOT a full-market or out-of-sample test.",
        "Adjusted prices and fractional synthetic units: NOT executable A-share lots or corporate-action accounting.",
        "No historical constituents, fundamentals, industry/size neutralization, or verified trading-status calendar.",
        "Daily-bar liquidity approximation; no capacity/partial fills, intraday queue, exact price-limit or delisting model.",
        "Costs are constant scenario inputs, not a historical tax/fee schedule. Ending holdings are not liquidated.",
        "RankIC/groups use gross forward open returns; missing future labels are excluded and coverage is reported.",
    ]
    if len(prices) < 30:
        warnings.append(f"Small universe ({len(prices)} stocks): unstable IC/groups and performance estimates.")
    last_date = max(frame.index.max() for frame in prices.values())
    if config.end and pd.Timestamp(config.end) > last_date:
        warnings.append(f"Requested end exceeds cache; actual last available date is {last_date.date()}.")
    if strategy["metrics"]["stale_valuation_days"] or baseline["metrics"]["stale_valuation_days"]:
        warnings.append("Held stocks have missing bars; past-close valuation may understate drawdown.")
    return {
        "metadata": {
            "schema_version": 1, "engine": f"backtrader {bt.__version__}",
            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "fingerprint": price_fingerprint(prices), "codes": list(prices),
            "actual_start": str(calendar[0].date()), "actual_end": str(calendar[-1].date()),
            "factors": asdict(factors), "portfolio": asdict(config), "warnings": warnings,
            "eligibility_factors": list(eligibility_factors) if eligibility_factors is not None else [
                name for name, weight in factors.weights.items() if weight > 0
            ],
        },
        "strategy": strategy, "baseline": baseline, "comparison": comparison,
        "comparison_metrics": comparison_metrics, "yearly": pd.DataFrame(yearly),
        "selections": pd.concat(selections, ignore_index=True),
        "schedule": pd.DataFrame(schedule),
        "diagnostics": factor_diagnostics(prices, panel, list(plans), config.rebalance_every, config.block_one_price),
        "factor_coverage": panel.groupby("date").eligible.agg(["sum", "count"]).reset_index(),
    }


def report_json(result) -> str:
    def encode(value):
        if isinstance(value, pd.DataFrame):
            return json.loads(value.to_json(orient="records", date_format="iso", double_precision=12))
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [encode(item) for item in value]
        if isinstance(value, (np.integer, np.floating)):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    return json.dumps(encode(result), ensure_ascii=False, indent=2, allow_nan=False)
