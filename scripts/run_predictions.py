#!/usr/bin/env python3
"""
Run predictions for one or all symbols.

Usage:
    # Single symbol, single timeframe
    python scripts/run_predictions.py --symbol RELIANCE.NS --timeframe today

    # Single symbol, all timeframes
    python scripts/run_predictions.py --symbol TCS.NS --all-timeframes

    # All symbols, single timeframe
    python scripts/run_predictions.py --all-symbols --timeframe today

    # All symbols, all timeframes
    python scripts/run_predictions.py --all-symbols --all-timeframes

    # Save results to JSON
    python scripts/run_predictions.py --all-symbols --timeframe today --save

    # Filter by signal
    python scripts/run_predictions.py --all-symbols --timeframe today --filter UP
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ── Ensure project root is in path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import get_symbols, get_active_market_name, get_market_config
from app.core.constants import TIMEFRAMES
from app.core.logger import get_logger

logger = get_logger(__name__)

OUTPUT_DIR = ROOT / "outputs" / "predictions"


# ─── Core Functions ───────────────────────────────────────────────────────────

def predict_single(
    symbol:    str,
    timeframe: str,
) -> dict:
    """Run prediction for a single symbol + timeframe."""
    from models.prediction.predictor import Predictor

    start = time.time()
    try:
        predictor = Predictor(timeframe=timeframe)
        result    = predictor.predict(symbol=symbol)
        elapsed   = round(time.time() - start, 2)

        return {
            "status":     "success",
            "symbol":     symbol,
            "timeframe":  timeframe,
            "signal":     result["signal"],
            "confidence": result["confidence"],
            "probability": result["probability"],
            "model_used": result["model_used"],
            "timestamp":  result["timestamp"],
            "elapsed_s":  elapsed,
        }

    except FileNotFoundError:
        elapsed = round(time.time() - start, 2)
        return {
            "status":    "failed",
            "symbol":    symbol,
            "timeframe": timeframe,
            "error":     (
                f"Model not found. Train first: "
                f"python scripts/train_model.py "
                f"--symbol {symbol} --timeframe {timeframe}"
            ),
            "elapsed_s": elapsed,
        }

    except Exception as e:
        elapsed = round(time.time() - start, 2)
        logger.error(f"Prediction failed -> {symbol}/{timeframe}: {e}", exc_info=True)
        return {
            "status":    "failed",
            "symbol":    symbol,
            "timeframe": timeframe,
            "error":     str(e),
            "elapsed_s": elapsed,
        }


def predict_all_timeframes(symbol: str) -> dict:
    """Run predictions for a single symbol across all timeframes."""
    results = {}
    for timeframe in TIMEFRAMES:
        results[timeframe] = predict_single(symbol, timeframe)
    return results


def predict_all_symbols(timeframe: str) -> dict:
    """Run predictions for all market symbols for a single timeframe."""
    symbols = get_symbols()
    results = {}
    for symbol in symbols:
        results[symbol] = predict_single(symbol, timeframe)
    return results


def predict_all() -> dict:
    """Run predictions for all symbols × all timeframes."""
    symbols = get_symbols()
    results = {}
    for symbol in symbols:
        results[symbol] = predict_all_timeframes(symbol)
    return results


# ─── Output Helpers ───────────────────────────────────────────────────────────

def _signal_icon(signal: str) -> str:
    return {"UP": "🟢", "DOWN": "🔴", "HOLD": "🟡"}.get(signal, "⚪")


def _print_result(result: dict) -> None:
    if result.get("status") == "success":
        icon = _signal_icon(result["signal"])
        conf = result["confidence"]
        bar  = _confidence_bar(conf)
        print(
            f"  {icon} {result['symbol']:20s} | "
            f"{result['timeframe']:12s} | "
            f"signal={result['signal']:4s} | "
            f"conf={conf:.2f} {bar} | "
            f"model={result['model_used']:12s} | "
            f"{result['elapsed_s']}s"
        )
    else:
        print(
            f"  ❌ {result.get('symbol', '?'):20s} | "
            f"{result.get('timeframe', '?'):12s} | "
            f"ERROR: {result.get('error', 'unknown')}"
        )


def _confidence_bar(conf: float, width: int = 10) -> str:
    """Visual confidence bar e.g. [████████░░] 0.82"""
    filled = round(conf * width)
    return f"[{'█' * filled}{'░' * (width - filled)}]"


def _print_summary(results: list[dict]) -> None:
    valid   = [r for r in results if r.get("status") == "success"]
    failed  = [r for r in results if r.get("status") == "failed"]
    total_t = sum(r.get("elapsed_s", 0) for r in results)

    up_count   = sum(1 for r in valid if r.get("signal") == "UP")
    down_count = sum(1 for r in valid if r.get("signal") == "DOWN")
    hold_count = sum(1 for r in valid if r.get("signal") == "HOLD")

    avg_conf = (
        sum(r["confidence"] for r in valid) / len(valid)
        if valid else 0.0
    )

    print(f"\n{'═'*70}")
    print(f"  Prediction Summary")
    print(f"{'─'*70}")
    print(f"  Total     : {len(results)}")
    print(f"  Success   : {len(valid)} ✅   Failed: {len(failed)} ❌")
    print(f"  Signals   : 🟢 UP={up_count}  🔴 DOWN={down_count}  🟡 HOLD={hold_count}")
    print(f"  Avg Conf  : {avg_conf:.4f}")
    print(f"  Total Time: {round(total_t, 2)}s")
    print(f"{'═'*70}\n")


def _filter_results(results: list[dict], signal: str) -> list[dict]:
    """Filter predictions by signal type."""
    return [
        r for r in results
        if r.get("status") == "success" and r.get("signal") == signal.upper()
    ]


def _save_results(results: list[dict], label: str) -> Path:
    """Save prediction results to JSON file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts       = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = OUTPUT_DIR / f"predictions_{label}_{ts}.json"

    market_cfg = get_market_config()
    output = {
        "meta": {
            "market":       get_active_market_name(),
            "currency":     market_cfg.get("currency", "INR"),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total":        len(results),
            "success":      sum(1 for r in results if r.get("status") == "success"),
        },
        "predictions": results,
    }

    with open(filename, "w") as f:
        json.dump(output, f, indent=2, default=str)

    return filename


def _print_signal_table(results: list[dict]) -> None:
    """
    Print a clean signal table — useful for scanning
    all symbols at a glance.
    """
    valid = [r for r in results if r.get("status") == "success"]
    if not valid:
        return

    print(f"\n{'─'*60}")
    print(f"  {'Symbol':<20} {'Signal':<8} {'Confidence':<12} {'Model'}")
    print(f"{'─'*60}")

    # Sort: UP first -> DOWN -> HOLD, then by confidence desc
    order  = {"UP": 0, "DOWN": 1, "HOLD": 2}
    sorted_results = sorted(
        valid,
        key=lambda r: (order.get(r["signal"], 3), -r["confidence"]),
    )

    for r in sorted_results:
        icon = _signal_icon(r["signal"])
        print(
            f"  {r['symbol']:<20} "
            f"{icon} {r['signal']:<6} "
            f"{r['confidence']:.4f}       "
            f"{r['model_used']}"
        )
    print(f"{'─'*60}\n")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run market predictions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── Target ────────────────────────────────────────────────────────────────
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--symbol",
        type=str,
        help="Ticker e.g. RELIANCE.NS, TCS.NS, ^NSEI",
    )
    target.add_argument(
        "--all-symbols",
        action="store_true",
        help="Run predictions for all symbols in market config",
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
        help="Predict across all timeframes",
    )

    # ── Options ───────────────────────────────────────────────────────────────
    parser.add_argument(
        "--filter",
        type=str,
        choices=["UP", "DOWN", "HOLD"],
        default=None,
        help="Only show predictions with this signal",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save predictions to outputs/predictions/",
    )
    parser.add_argument(
        "--table",
        action="store_true",
        help="Print clean signal table after predictions",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="Only show predictions with confidence >= this value",
    )

    args = parser.parse_args()

    # ── Validate ──────────────────────────────────────────────────────────────
    if not args.symbol and not args.all_symbols:
        parser.error("Provide --symbol SYMBOL or --all-symbols")
    if not args.timeframe and not args.all_timeframes:
        parser.error("Provide --timeframe TIMEFRAME or --all-timeframes")

    # ── Header ────────────────────────────────────────────────────────────────
    market_cfg = get_market_config()
    print(f"\n{'═'*70}")
    print(f"  AI Market Predictor — Predictions")
    print(f"  Market   : {get_active_market_name().upper()} "
          f"({market_cfg.get('name', '')})")
    print(f"  Currency : {market_cfg.get('currency', 'INR')}")
    if args.filter:
        print(f"  Filter   : {_signal_icon(args.filter)} {args.filter} only")
    if args.min_confidence > 0:
        print(f"  Min Conf : {args.min_confidence}")
    print(f"{'═'*70}\n")

    # ── Run predictions ───────────────────────────────────────────────────────
    all_results = []
    symbols    = get_symbols() if args.all_symbols  else [args.symbol]
    timeframes = TIMEFRAMES   if args.all_timeframes else [args.timeframe]

    for symbol in symbols:
        for timeframe in timeframes:
            result = predict_single(symbol, timeframe)

            # Apply confidence filter
            if (
                result.get("status") == "success"
                and result["confidence"] < args.min_confidence
            ):
                result["status"]  = "filtered"
                result["reason"]  = f"confidence {result['confidence']:.4f} < {args.min_confidence}"

            all_results.append(result)

            # Only print if passes signal filter
            if args.filter and result.get("signal") != args.filter:
                continue
            if result.get("status") == "filtered":
                continue

            _print_result(result)

    # ── Signal filter summary ─────────────────────────────────────────────────
    if args.filter:
        matched = _filter_results(all_results, args.filter)
        print(f"\n  Found {len(matched)} {_signal_icon(args.filter)} "
              f"{args.filter} signal(s) out of {len(all_results)} predictions\n")

    # ── Signal table ──────────────────────────────────────────────────────────
    if args.table:
        _print_signal_table(all_results)

    # ── Summary ───────────────────────────────────────────────────────────────
    _print_summary(all_results)

    # ── Save ──────────────────────────────────────────────────────────────────
    if args.save:
        label = (
            f"{args.symbol}_{args.timeframe}"
            if args.symbol
            else f"all_{args.timeframe or 'all'}"
        )
        path = _save_results(all_results, label)
        print(f"  💾 Results saved -> {path}\n")

    # Exit with error code if any failed
    failed = sum(1 for r in all_results if r.get("status") == "failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
