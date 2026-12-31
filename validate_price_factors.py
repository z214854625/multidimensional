"""Run a reproducible offline robustness study; never overwrite old reports."""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import sqlite3

from core.market_benchmarks import BENCHMARKS, DEFAULT_INDEX_CACHE, load_saved_index_history
from core.portfolio_backtest import PortfolioConfig, report_json
from core.price_factor_validation import run_price_factor_study, study_markdown
from core.research_data import DEFAULT_DB, load_cached_prices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--codes", nargs="+")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--index-cache-dir", type=Path, default=DEFAULT_INDEX_CACHE)
    parser.add_argument("--primary-only", action="store_true", help="Only seven matched primary experiments.")
    args = parser.parse_args()
    output = args.output_dir or Path("reports") / ("price_factors_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    if output.exists():
        parser.error(f"Refusing to overwrite existing output directory: {output}")
    started_at = datetime.now().astimezone().isoformat()
    try:
        snapshot = load_cached_prices(args.codes, args.db)
        indices, index_errors = {}, {}
        for key in BENCHMARKS:
            try:
                frame, provenance = load_saved_index_history(key, args.index_cache_dir)
                indices[key] = {"history": frame, "provenance": provenance}
            except (ValueError, KeyError, TypeError, OSError) as exc:
                index_errors[key] = str(exc)
        study = run_price_factor_study(
            snapshot.prices, config=PortfolioConfig(start=args.start, end=args.end),
            full_sensitivity=not args.primary_only, indices=indices,
            progress=lambda n, total, case: print(
                f"[{n}/{total}] {case['id']} {case['family']} {case['variant']} {case['cost']}", flush=True,
            ),
        )
        study["cache_coverage"] = snapshot.coverage
        study["index_load_errors"] = index_errors
        root = Path(__file__).resolve().parent
        study["execution"] = {
            "started_at": started_at, "finished_at": datetime.now().astimezone().isoformat(),
            "database": str(Path(args.db).resolve()), "network_access": False,
            "implementation_sha256": {
                name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                for name in (
                    "validate_price_factors.py", "core/price_factor_validation.py",
                    "core/factors.py", "core/portfolio_backtest.py",
                    "core/research_data.py", "core/market_benchmarks.py",
                )
            },
        }
        output.mkdir(parents=True, exist_ok=False)
        with (output / "report.json").open("x", encoding="utf-8") as handle:
            handle.write(report_json(study))
        with (output / "REPORT.md").open("x", encoding="utf-8") as handle:
            handle.write(study_markdown(study))
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print("\nPrimary experiments (net returns, decimal units):")
    print(study["summary"].query("family == 'primary'")[[
        "variant", "strategy_return", "baseline_return", "return_difference",
        "max_drawdown", "strategy_stale_days",
    ]].to_string(index=False))
    print(f"\nCompleted: {study['metadata']['experiments_completed']} experiments")
    print(f"Data quality: {study['metadata']['data_quality']}; efficacy NOT established")
    print(f"Report: {(output / 'REPORT.md').resolve()}")
    print(f"Full inputs, protocol and results: {(output / 'report.json').resolve()}")
    for key, error in index_errors.items():
        print(f"Unavailable saved index {key}: {error}")


if __name__ == "__main__":
    main()
