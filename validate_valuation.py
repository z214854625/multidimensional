"""Compare one archived forecast vintage against later, same-basis annual results."""

import argparse
import csv
from datetime import date, datetime
from math import isfinite
from pathlib import Path

import pandas as pd

from core.valuation_snapshot import read_snapshot


def evaluate(snapshot, actuals, as_of):
    records = read_snapshot(snapshot)
    header = next(records)
    if not header['independent']:
        raise ValueError('统一参数快照不含逐财年经营预算')
    cutoff = datetime.fromisoformat(header['created']).date()
    if cutoff > as_of:
        raise ValueError('核验日早于快照保存日')
    outcomes = {}
    for row in actuals:
        published = date.fromisoformat(row['announced'])
        year = int(row['year'])
        if published.year < year:
            raise ValueError('披露日期早于财年')
        if not cutoff < published <= as_of:
            continue
        key = row['market'], row['code'], year, row['currency']
        if key in outcomes:
            raise ValueError(f'重复实际值，须先选定同一披露口径：{key}')
        values = tuple(float(row[k]) for k in ('revenue', 'profit', 'eps'))
        if not all(map(isfinite, values)) or values[0] <= 0:
            raise ValueError(f'无效实际值：{key}')
        outcomes[key] = values
    rows = []
    skipped = 0
    for record in records:
        if record.get('blockers') or not record.get('plans'):
            skipped += 1
            continue
        for case, plan in record['plans'].items():
            start = record['drivers']['outlook']['paths'][case]
            for horizon, forecast in enumerate(plan, 1):
                year = start['year'] + horizon
                key = record['market'], record['code'], year, record['report']['currency']
                result = dict(market=key[0], code=key[1], year=year, currency=key[3], scenario=case,
                              horizon=horizon, matched=key in outcomes, forecast_eps=forecast['eps'])
                if key in outcomes:
                    sales, profit, eps = outcomes[key]
                    result.update(actual_eps=eps, eps_error=forecast['eps'] - eps,
                                  eps_absolute_error=abs(forecast['eps'] - eps),
                                  below_forecast=int(eps < forecast['eps']),
                                  margin_error_pp=100 * (forecast['margin'] - profit / sales),
                                  sales_error=forecast['sales'] * start['shares'] - sales,
                                  profit_error=forecast['eps'] * start['shares'] - profit)
                rows.append(result)
    return pd.DataFrame(rows), skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('actuals', type=Path)
    parser.add_argument('--as-of', type=date.fromisoformat, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    with args.actuals.open(encoding='utf-8-sig', newline='') as stream:
        frame, skipped = evaluate(args.snapshot, csv.DictReader(stream), args.as_of)
    print(f'未形成预测或财务口径待核验的股票：{skipped}')
    if frame.empty:
        print('无可核验的预测。')
        return
    if args.output:
        frame.to_csv(args.output, index=False, encoding='utf-8-sig', mode='x')
    if not frame.matched.any():
        print('尚无可匹配的后续披露，不计算误差。')
        return
    print(frame.groupby(['market', 'currency', 'scenario', 'horizon']).agg(
        forecasts=('matched', 'size'), verified=('matched', 'sum'), eps_mae=('eps_absolute_error', 'mean'),
        eps_bias=('eps_error', 'mean'), margin_bias_pp=('margin_error_pp', 'mean'),
        below_rate=('below_forecast', 'mean')).to_string())


if __name__ == '__main__':
    main()
