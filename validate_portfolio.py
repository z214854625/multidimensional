"""Reproduce the local-cache portfolio experiment without Streamlit."""

import argparse
from pathlib import Path
import sqlite3

from core.factors import FactorConfig
from core.market_benchmarks import BENCHMARKS, DEFAULT_INDEX_CACHE, add_market_benchmarks
from core.portfolio_backtest import PortfolioConfig, report_json, run_validation
from core.research_data import DEFAULT_DB, load_cached_prices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--codes", nargs="+")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--rebalance", type=int, default=20)
    parser.add_argument("--commission-bps", type=float, default=3.0)
    parser.add_argument("--sell-tax-bps", type=float, default=5.0)
    parser.add_argument("--slippage-bps", type=float, default=10.0)
    parser.add_argument("--primary-benchmark", choices=list(BENCHMARKS), default="csi300")
    parser.add_argument("--no-market-benchmarks", action="store_true", help="Run without online index references.")
    parser.add_argument("--benchmark-cache-dir", type=Path, default=DEFAULT_INDEX_CACHE)
    parser.add_argument("--refresh-benchmarks", action="store_true", help="Refresh saved index snapshots.")
    parser.add_argument("--json", action="store_true", help="Print the complete report as JSON to stdout.")
    parser.add_argument("--output", type=Path, help="Write a new JSON report file; never overwrite an existing file.")
    args = parser.parse_args()
    try:
        snapshot = load_cached_prices(args.codes, args.db)
        result = run_validation(snapshot.prices, FactorConfig(), PortfolioConfig(
            start=args.start, end=args.end, top_n=args.top_n, min_universe=max(3, args.top_n),
            rebalance_every=args.rebalance, commission=args.commission_bps / 10_000,
            sell_tax=args.sell_tax_bps / 10_000, slippage=args.slippage_bps / 10_000,
        ))
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    result["cache_coverage"] = snapshot.coverage
    result = add_market_benchmarks(
        result, primary=args.primary_benchmark, enabled=not args.no_market_benchmarks,
        cache_dir=args.benchmark_cache_dir, refresh=args.refresh_benchmarks,
    )
    if args.output:
        try:
            with args.output.open("x", encoding="utf-8") as file:
                file.write(report_json(result))
        except OSError as exc:
            parser.error(str(exc))
    if args.json:
        print(report_json(result))
        return
    meta = result["metadata"]
    print(f"Research window: {meta['actual_start']} -> {meta['actual_end']}")
    print(f"Stocks: {len(meta['codes'])}; data SHA256: {meta['fingerprint']}")
    lagging = snapshot.coverage[snapshot.coverage.last_date < meta["actual_end"]]
    if not lagging.empty:
        print(
            f"WARNING: {len(lagging)} stocks end before the portfolio window ends; "
            f"earliest stock endpoint: {lagging.last_date.min()}. Tail valuations may be stale."
        )
    for name in ("strategy", "baseline"):
        print("\nSTRATEGY" if name == "strategy" else "\nSAME-POOL EQUAL WEIGHT (selection control)")
        for key, value in result[name]["metrics"].items():
            print(f"  {key}: {value}")
    print(
        "\nStrategy minus same-pool equal weight: "
        f"{result['comparison_metrics']['total_return_difference'] * 100:.2f} percentage points"
    )
    print("\nYEARLY RETURNS\n" + result["yearly"].to_string(index=False))
    print("\nMARKET REFERENCES (price indices; no dividend reinvestment or trading costs)")
    print(f"Primary: {args.primary_benchmark}; selection control: SAME-POOL EQUAL WEIGHT")
    for key, reference in result["market_benchmarks"].items():
        print(f"\n{reference['name']} ({reference['symbol']}): {reference['status']}")
        if reference["status"] == "ok":
            metrics = reference["metrics"]
            print(f"  Cumulative return: {metrics['total_return']:.2%}")
            print(f"  Strategy minus index: {metrics['total_return_difference'] * 100:.2f} percentage points")
            print(reference["yearly"].to_string(index=False))
        elif reference.get("error"):
            print(f"  {reference['error']}")
        provenance = reference.get("provenance", {})
        if provenance:
            print(f"  Source: {provenance['source']}; retrieved: {provenance['retrieved_at']}")
            print(f"  Cache: {provenance['cache_status']}")
        for warning in provenance.get("warnings", []):
            print(f"  WARNING: {warning}")
    print("\nRANK IC\n" + result["diagnostics"]["ic_summary"].to_string(index=False))
    print("\nLIMITATIONS")
    for warning in meta["warnings"]:
        print(f"- {warning}")


if __name__ == "__main__":
    main()
