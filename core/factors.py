"""Causal price factors, cross-sectional ranks, and separate forward labels."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.research_data import normalize_prices


FACTOR_NAMES = ("momentum", "reversal", "low_volatility")


@dataclass(frozen=True)
class FactorConfig:
    momentum_window: int = 63
    momentum_skip: int = 5
    reversal_window: int = 5
    volatility_window: int = 20
    momentum_weight: float = 1.0
    reversal_weight: float = 1.0
    low_volatility_weight: float = 1.0

    def validate(self):
        windows = (
            self.momentum_window, self.momentum_skip,
            self.reversal_window, self.volatility_window,
        )
        if any(not isinstance(v, int) for v in windows):
            raise ValueError("Factor windows must be integers.")
        if not 0 <= self.momentum_skip < self.momentum_window:
            raise ValueError("Momentum skip must be below the momentum window.")
        if self.reversal_window < 1 or self.volatility_window < 2:
            raise ValueError("Reversal window >= 1 and volatility window >= 2 required.")
        weights = np.array(list(self.weights.values()))
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("Factor weights must be finite, nonnegative, and not all zero.")

    @property
    def weights(self):
        return {name: getattr(self, name + "_weight") for name in FACTOR_NAMES}


def factor_panel(prices, config=FactorConfig(), *, eligibility_factors=None) -> pd.DataFrame:
    config.validate()
    active = [name for name, weight in config.weights.items() if weight > 0]
    required = active if eligibility_factors is None else list(eligibility_factors)
    if not set(active) <= set(required) or not set(required) <= set(FACTOR_NAMES):
        raise ValueError("Eligibility factors must include active factors and contain known names only.")
    prices = normalize_prices(prices)
    calendar = pd.DatetimeIndex(sorted(set().union(*(f.index for f in prices.values()))))
    pieces = []
    for code, source in prices.items():
        frame = source.reindex(calendar)
        close = frame.close.where(frame.volume > 0)
        returns = close.pct_change(fill_method=None)
        raw = pd.DataFrame(index=calendar)
        raw["momentum"] = close.shift(config.momentum_skip) / close.shift(config.momentum_window) - 1
        raw["reversal"] = -close.pct_change(config.reversal_window, fill_method=None)
        raw["low_volatility"] = -returns.rolling(config.volatility_window).std(ddof=1)
        # A suspended/missing signal-day observation is never a candidate.
        raw.loc[close.isna(), list(FACTOR_NAMES)] = np.nan
        raw["code"] = code
        raw.index.name = "date"
        pieces.append(raw.reset_index())
    panel = pd.concat(pieces, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    panel["eligible"] = panel[required].notna().all(axis=1)
    for name in FACTOR_NAMES:
        values = panel[name].where(panel.eligible)
        grouped = values.groupby(panel.date)
        rank = grouped.rank(method="average")
        count = grouped.transform("count")
        panel[name + "_rank"] = (2 * (rank - 1) / (count - 1).replace(0, np.nan) - 1).where(
            count > 1, 0.0
        ).where(values.notna())
    panel["score"] = sum(
        panel[name + "_rank"] * config.weights[name] for name in active
    ) / sum(config.weights[name] for name in active)
    return panel.sort_values(["date", "code"]).reset_index(drop=True)


def factor_diagnostics(prices, panel, signal_dates, horizon, block_one_price=True):
    """Gross, non-compounded open(t+1) -> open(t+1+h) research labels."""
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Forward horizon must be a positive integer.")
    calendar = pd.DatetimeIndex(sorted(panel.date.unique()))
    labels = []
    for code, frame in prices.items():
        aligned = frame.reindex(calendar)
        valid = (aligned.volume > 0) & aligned.open.notna()
        if block_one_price:
            valid &= aligned.high > aligned.low
        opens = aligned.open.where(valid)
        future_return = opens.shift(-(horizon + 1)) / opens.shift(-1) - 1
        labels.append(pd.DataFrame({
            "date": calendar, "code": code, "forward_return": future_return.to_numpy(),
        }))
    sample = panel[panel.date.isin(signal_dates) & panel.eligible].merge(
        pd.concat(labels, ignore_index=True), on=["date", "code"], how="left", validate="one_to_one"
    )
    ic_rows, group_rows, coverage_rows = [], [], []
    for date, candidates in sample.groupby("date", sort=True):
        observed = candidates.dropna(subset=["forward_return"])
        coverage_rows.append({
            "date": date, "candidates": len(candidates), "labeled": len(observed),
            "label_coverage": len(observed) / len(candidates),
        })
        for name in (*FACTOR_NAMES, "score"):
            pair = observed.dropna(subset=[name])
            ic = np.nan
            if len(pair) >= 3 and pair[name].nunique() > 1 and pair.forward_return.nunique() > 1:
                ic = pair[name].rank().corr(pair.forward_return.rank())
            ic_rows.append({"date": date, "factor": name, "rank_ic": ic, "n": len(pair)})
        # Assign groups BEFORE dropping unavailable labels, avoiding hindsight re-ranking.
        ordered = candidates.sort_values(["score", "code"], ascending=[True, True])
        if len(ordered) >= 3:
            for group, positions in enumerate(np.array_split(np.arange(len(ordered)), 3), 1):
                members = ordered.iloc[positions]
                group_rows.append({
                    "date": date, "group": group, "candidates": len(members),
                    "labeled": int(members.forward_return.notna().sum()),
                    "forward_return": members.forward_return.mean(),
                })
    ic = pd.DataFrame(ic_rows, columns=["date", "factor", "rank_ic", "n"])
    summary = ic.groupby("factor").rank_ic.agg(["count", "mean", "std"]).reset_index()
    summary["ic_ir"] = summary["mean"] / summary["std"].replace(0, np.nan)
    return {
        "ic": ic,
        "ic_summary": summary,
        "groups": pd.DataFrame(group_rows, columns=["date", "group", "candidates", "labeled", "forward_return"]),
        "label_coverage": pd.DataFrame(coverage_rows),
    }
