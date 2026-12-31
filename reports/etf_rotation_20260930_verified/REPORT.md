# Sector ETF Rotation Research

Observed window: 2024-01-02 to 2026-09-30.
Input fingerprint: `0e9a5ba79d084644369594b50d73931a84d96acf5fead98f653eef8d2d07597e`.
Protocol fingerprint: `6d7bda535ff20f8c65c735b975be317d9c530bd837073bbe0358e65718ee8e4b`.

| Account | Net return | Difference vs equal weight (pp) | Max drawdown | Mean cash weight |
|---|---:|---:|---:|---:|
| strategy | 44.83% | +8.78 | -13.15% | 3.13% |
| price_only | 45.86% | +9.81 | -12.58% | 2.14% |
| baseline | 36.05% | +0.00 | -14.77% | 2.15% |

Correlation-constrained minus price-only net return: -1.02 pp.
This comparison does not establish that the constraint adds value.

## Input Coverage

| ETF | Sector | First bar | Last bar | Source |
|---|---|---|---|---|
| 159611 | 电力公用事业 | 2022-01-07 | 2026-09-30 | Tencent/newfqkline/day+Sina/identity_qfq |
| 159928 | 主要消费 | 2022-01-04 | 2026-09-30 | Tencent/newfqkline/qfqday |
| 512010 | 医药 | 2022-01-04 | 2026-09-30 | Tencent/newfqkline/qfqday |
| 512480 | 半导体 | 2022-01-04 | 2026-09-30 | Tencent/newfqkline/qfqday |
| 512800 | 银行 | 2022-01-04 | 2026-09-30 | Tencent/newfqkline/qfqday |
| 515220 | 煤炭 | 2022-01-04 | 2026-09-30 | Tencent/newfqkline/qfqday |

Internal missing observed-union sessions: 0.
The ETF-observed union is not an independently verified exchange trading calendar.
Account ledger audits passed: True.

## Market References

- csi300: unavailable. Calendar mismatch: 1 missing index dates, 0 extra index dates.
- csi500: unavailable. Calendar mismatch: 1 missing index dates, 0 extra index dates.

## Protocol

```json
{
  "factors": {
    "momentum_window": 63,
    "momentum_skip": 5,
    "reversal_window": 5,
    "volatility_window": 20,
    "momentum_weight": 1.0,
    "reversal_weight": 1.0,
    "low_volatility_weight": 1.0
  },
  "portfolio": {
    "start": "2024-01-01",
    "end": "2026-09-30",
    "initial_cash": 1000000.0,
    "top_n": 3,
    "rebalance_every": 20,
    "min_universe": 3,
    "cash_reserve": 0.02,
    "max_weight": 0.4,
    "commission": 0.0003,
    "sell_tax": 0,
    "slippage": 0.001,
    "block_one_price": true
  },
  "correlation": {
    "window": 120,
    "min_observations": 90,
    "max_correlation": 0.6
  },
  "selection": "score_desc_code_asc_greedy_pairwise_ceiling",
  "unused_slots": "cash_no_redistribution",
  "insufficient_universe": "target_cash_all_accounts",
  "eligibility": "same_factor_and_individual_return_coverage_for_all_three_accounts",
  "signal_execution": "close_t_to_next_observed_open"
}
```

## Limitations

- Fixed present-day sector ETF universe: selection/survivorship bias; not full-market or out-of-sample.
- Low past return correlation is a constraint, not a promise of future diversification or negative correlation.
- Provider-adjusted prices and fractional units; not executable lots or verified dividend/corporate-action accounting.
- Downloaded adjusted histories are not point-in-time vintages; later provider revisions can change past signals.
- The correlation ceiling applies to signal targets; blocked trades and price drift can violate actual exposure targets.
- Unused target slots stay in cash. Different market exposure may explain return and drawdown differences.
- Constant commission/slippage/extra-sell-fee scenarios; cash earns zero, terminal positions are not liquidated.
- Daily OHLCV approximates tradability; no spread, capacity, partial-fill, intraday limit, or verified status model.
- Data stops at the earliest ETF end date; internal missing bars are not filled for signals or correlations.
- Market price indices are references only; they exclude dividend reinvestment and portfolio trading costs.

**This is an exploratory research result, not evidence of stable excess return.**
