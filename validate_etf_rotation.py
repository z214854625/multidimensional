"""Download or replay isolated sector ETF snapshots and export a matched study."""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path

from core.etf_data import DEFAULT_ETF_CACHE, load_etf_pool
from core.etf_rotation import CorrelationConfig, rotation_markdown, run_etf_rotation
from core.factors import FactorConfig
from core.market_benchmarks import BENCHMARKS, load_saved_index_history
from core.portfolio_backtest import PortfolioConfig, report_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codes", nargs="+")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--history-start", default="2022-01-01")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_ETF_CACHE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--rebalance", type=int, default=20)
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--min-observations", type=int, default=90)
    parser.add_argument("--max-correlation", type=float, default=0.60)
    parser.add_argument("--max-weight", type=float, default=0.4)
    args = parser.parse_args()
    output = args.output_dir or Path("reports") / ("etf_rotation_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    if output.exists():
        parser.error(f"Refusing to overwrite existing output directory: {output}")
    if args.offline and args.refresh:
        parser.error("--offline and --refresh are mutually exclusive.")
    started = datetime.now().astimezone().isoformat()
    try:
        corr = CorrelationConfig(args.window, args.min_observations, args.max_correlation)
        config = PortfolioConfig(
            start=args.start, end=args.end, top_n=args.top_n,
            min_universe=max(3, args.top_n), rebalance_every=args.rebalance, sell_tax=0,
            max_weight=args.max_weight,
        )
        corr.validate()
        config.validate()
        data = load_etf_pool(
            args.codes, start=args.history_start, end=args.end, cache_dir=args.cache_dir,
            offline=args.offline, refresh=args.refresh,
            progress=lambda n, total, code: print(f"[{n}/{total}] ETF {code}", flush=True),
        )
        indices, errors = {}, {}
        for key in BENCHMARKS:
            try:
                frame, provenance = load_saved_index_history(key)
                indices[key] = {"history": frame, "provenance": provenance}
            except (ValueError, KeyError, TypeError, OSError) as exc:
                errors[key] = str(exc)
        result = run_etf_rotation(data.prices, FactorConfig(), config, corr, indices=indices)
        result.update(cache_coverage=data.coverage, provenance=data.provenance, universe=data.universe,
                      index_load_errors=errors)
        root = Path(__file__).resolve().parent
        result["execution"] = {
            "started_at": started, "finished_at": datetime.now().astimezone().isoformat(),
            "offline": args.offline, "source_fingerprint": data.fingerprint,
            "implementation_sha256": {
                path: hashlib.sha256((root / path).read_bytes()).hexdigest()
                for path in (
                    "validate_etf_rotation.py", "core/etf_data.py", "core/etf_rotation.py",
                    "core/factors.py", "core/portfolio_backtest.py", "core/price_factor_validation.py",
                    "core/research_data.py", "core/market_benchmarks.py",
                )
            },
        }
        output.mkdir(parents=True, exist_ok=False)
        with (output / "report.json").open("x", encoding="utf-8") as handle:
            handle.write(report_json(result))
        with (output / "REPORT.md").open("x", encoding="utf-8") as handle:
            handle.write(rotation_markdown(result))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(result["summary"][[
        "account", "total_return", "return_difference", "max_drawdown", "average_cash_weight",
    ]].to_string(index=False))
    print(f"Actual window: {result['metadata']['actual_start']} to {result['metadata']['actual_end']}")
    print(f"All account audits passed: {all(a['passed'] for a in result['account_audits'].values())}")
    print(f"Report: {(output / 'REPORT.md').resolve()}")
    print("Exploratory research only; efficacy NOT established.")


if __name__ == "__main__":
    main()
