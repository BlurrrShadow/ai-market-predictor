#!/usr/bin/env python3
"""
Run data pipeline for one or all symbols.

Usage:
    # Single symbol, single timeframe
    python scripts/run_pipeline.py --symbol RELIANCE.NS --timeframe today

    # Single symbol, all timeframes
    python scripts/run_pipeline.py --symbol TCS.NS --all-timeframes

    # All symbols, single timeframe
    python scripts/run_pipeline.py --all-symbols --timeframe today

    # All symbols, all timeframes
    python scripts/run_pipeline.py --all-symbols --all-timeframes

    # Force re-fetch (ignore cache)
    python scripts/run_pipeline.py --symbol INFY.NS --timeframe today --no-cache
"""

import argparse
import sys
import time
from pathlib import Path

# ── Ensure project root is in path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import get_symbols, get_active_market_name
from app.core.constants import TIMEFRAMES
from app.core.logger import get_logger

logger = get_logger(__name__)


# ─── Core Functions ───────────────────────────────────────────────────────────

def run_single(
    symbol:    str,
    timeframe: str,
    use_cache: bool = False,
) -> dict:
    """Run pipeline for a single symbol + timeframe."""
    from data_pipeline.pipeline import DataPipeline

    logger.info(f"Pipeline -> symbol={symbol} timeframe={timeframe}")
    start = time.time()

    try:
        pipeline = DataPipeline(timeframe=timeframe)
        df       = pipeline.run_for_symbol(
            symbol    = symbol,
            use_cache = use_cache,
        )
        elapsed = round(time.time() - start, 2)

        result = {
            "status":    "success",
            "symbol":    symbol,
            "timeframe": timeframe,
            "rows":      len(df),
            "cols":      len(df.columns),
            "elapsed_s": elapsed,
        }
        logger.info(f"Pipeline done -> {result}")
        return result

    except Exception as e:
        elapsed = round(time.time() - start, 2)
        logger.error(f"Pipeline failed -> symbol={symbol} timeframe={timeframe}: {e}")
        return {
            "status":    "failed",
            "symbol":    symbol,
            "timeframe": timeframe,
            "error":     str(e),
            "elapsed_s": elapsed,
        }


def run_all_timeframes(symbol: str, use_cache: bool = False) -> dict:
    """Run pipeline for a single symbol across all timeframes."""
    results = {}
    for timeframe in TIMEFRAMES:
        results[timeframe] = run_single(symbol, timeframe, use_cache)
    return results


def run_all_symbols(timeframe: str, use_cache: bool = False) -> dict:
    """Run pipeline for all market symbols for a single timeframe."""
    symbols = get_symbols()
    results = {}
    for symbol in symbols:
        results[symbol] = run_single(symbol, timeframe, use_cache)
    return results


def run_all(use_cache: bool = False) -> dict:
    """Run pipeline for all symbols × all timeframes."""
    symbols = get_symbols()
    results = {}
    for symbol in symbols:
        results[symbol] = run_all_timeframes(symbol, use_cache)
    return results


# ─── CLI ──────────────────────────────────────────────────────────────────────

def _print_result(result: dict, indent: int = 0) -> None:
    pad = " " * indent
    if result.get("status") == "success":
        print(
            f"{pad}[OK] {result['symbol']:20s} | "
            f"{result['timeframe']:12s} | "
            f"rows={result['rows']:5d} | "
            f"cols={result['cols']:3d} | "
            f"{result['elapsed_s']}s"
        )
    else:
        print(
            f"{pad}[FAIL] {result['symbol']:20s} | "
            f"{result['timeframe']:12s} | "
            f"ERROR: {result.get('error', 'unknown')}"
        )


def _print_summary(results: list[dict]) -> None:
    success = sum(1 for r in results if r.get("status") == "success")
    failed  = len(results) - success
    total_t = sum(r.get("elapsed_s", 0) for r in results)

    print(f"\n{'-'*60}")
    print(f"  Summary")
    print(f"{'-'*60}")
    print(f"  Total   : {len(results)}")
    print(f"  Success : {success} [OK]")
    print(f"  Failed  : {failed} [FAIL]")
    print(f"  Time    : {round(total_t, 2)}s")
    print(f"{'-'*60}")


def main():
    parser = argparse.ArgumentParser(
        description="Run data pipeline for Indian market symbols",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── Target ────────────────────────────────────────────────────────────────
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--symbol",
        type=str,
        help="Single ticker e.g. RELIANCE.NS, TCS.NS, ^NSEI",
    )
    target.add_argument(
        "--all-symbols",
        action="store_true",
        help=f"Run for all symbols in market config",
    )

    # ── Timeframe ─────────────────────────────────────────────────────────────
    tf_group = parser.add_mutually_exclusive_group()
    tf_group.add_argument(
        "--timeframe",
        type=str,
        choices=TIMEFRAMES,
        help=f"Timeframe: {TIMEFRAMES}",
    )
    tf_group.add_argument(
        "--all-timeframes",
        action="store_true",
        help="Run for all timeframes",
    )

    # ── Options ───────────────────────────────────────────────────────────────
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force fresh fetch, ignore cache",
    )
    parser.add_argument(
        "--async",
        dest="use_async",
        action="store_true",
        help="Dispatch via Celery workers (async mode)",
    )

    args = parser.parse_args()

    # ── Validate ──────────────────────────────────────────────────────────────
    if not args.symbol and not args.all_symbols:
        parser.error("Provide --symbol SYMBOL or --all-symbols")

    if not args.timeframe and not args.all_timeframes:
        parser.error("Provide --timeframe TIMEFRAME or --all-timeframes")

    use_cache = not args.no_cache

    # ── Header ────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  AI Market Predictor — Data Pipeline")
    print(f"  Market : {get_active_market_name().upper()}")
    print(f"  Mode   : {'async (Celery)' if args.use_async else 'sync'}")
    print(f"  Cache  : {'enabled' if use_cache else 'disabled'}")
    print(f"{'='*60}\n")

    # ── Async mode — dispatch to Celery ───────────────────────────────────────
    if args.use_async:
        from workers.pipeline_worker import run_pipeline, run_pipeline_all

        if args.all_symbols and args.all_timeframes:
            for tf in TIMEFRAMES:
                task = run_pipeline_all.apply_async(
                    kwargs = {"timeframe": tf, "use_cache": use_cache},
                    queue  = "pipeline",
                )
                print(f"  Dispatched -> timeframe={tf} task_id={task.id}")

        elif args.all_symbols:
            task = run_pipeline_all.apply_async(
                kwargs = {"timeframe": args.timeframe, "use_cache": use_cache},
                queue  = "pipeline",
            )
            print(f"  Dispatched -> timeframe={args.timeframe} task_id={task.id}")

        elif args.all_timeframes:
            for tf in TIMEFRAMES:
                task = run_pipeline.apply_async(
                    args  = [args.symbol, tf, use_cache],
                    queue = "pipeline",
                )
                print(f"  Dispatched -> {args.symbol}/{tf} task_id={task.id}")

        else:
            task = run_pipeline.apply_async(
                args  = [args.symbol, args.timeframe, use_cache],
                queue = "pipeline",
            )
            print(f"  Dispatched -> {args.symbol}/{args.timeframe} task_id={task.id}")

        print(f"\n  Monitor: celery -A workers.pipeline_worker flower\n")
        return

    # ── Sync mode ─────────────────────────────────────────────────────────────
    all_results = []

    if args.all_symbols and args.all_timeframes:
        results = run_all(use_cache)
        for symbol, tf_results in results.items():
            for tf, r in tf_results.items():
                _print_result(r)
                all_results.append(r)

    elif args.all_symbols:
        results = run_all_symbols(args.timeframe, use_cache)
        for r in results.values():
            _print_result(r)
            all_results.append(r)

    elif args.all_timeframes:
        results = run_all_timeframes(args.symbol, use_cache)
        for r in results.values():
            _print_result(r)
            all_results.append(r)

    else:
        result = run_single(args.symbol, args.timeframe, use_cache)
        _print_result(result)
        all_results.append(result)

    _print_summary(all_results)

    # Exit with error code if any failed
    failed = sum(1 for r in all_results if r.get("status") == "failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
