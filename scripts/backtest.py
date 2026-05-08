#!/usr/bin/env python3
"""
Run backtesting for one or all symbols.

Usage:
    # Single symbol, single timeframe
    python scripts/backtest.py --symbol RELIANCE.NS --timeframe today

    # Single symbol, all timeframes
    python scripts/backtest.py --symbol TCS.NS --all-timeframes

    # All symbols, single timeframe
    python scripts/backtest.py --all-symbols --timeframe today

    # All symbols, all timeframes
    python scripts/backtest.py --all-symbols --all-timeframes

    # Custom capital + cost
    python scripts/backtest.py --symbol RELIANCE.NS --timeframe today --capital 500000 --cost 0.001

    # Save report to JSON
    python scripts/backtest.py --all-symbols --timeframe today --save

    # Only show profitable strategies
    python scripts/backtest.py --all-symbols --timeframe today --filter-profit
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

OUTPUT_DIR = ROOT / "outputs" / "backtests"


# ─── Core Functions ───────────────────────────────────────────────────────────

def backtest_single(
    symbol:               str,
    timeframe:            str,
    initial_capital:      float = 100_000.0,
    confidence_threshold: float = 0.55,
    transaction_cost_pct: float = 0.001,
    slippage_pct:         float = 0.0005,
) -> dict:
    """Run full backtest for a single symbol + timeframe."""
    from data_pipeline.pipeline import DataPipeline
    from models.base.model_loader import ModelLoader
    from models.base.trainer import Trainer
    from evaluation.backtesting import Backtester
    from app.core.config import get_model_for_timeframe

    start = time.time()

    try:
        # ── Load dataset ──────────────────────────────────────────────────────
        pipeline = DataPipeline(timeframe=timeframe)
        df       = pipeline.load_dataset(symbol)

        if df is None or df.empty:
            raise FileNotFoundError(
                f"No dataset found for {symbol}/{timeframe}. "
                f"Run: python scripts/run_pipeline.py "
                f"--symbol {symbol} --timeframe {timeframe}"
            )

        # ── Load model + generate signals ────────────────────────────────────
        model_name = get_model_for_timeframe(timeframe)
        loader     = ModelLoader(timeframe=timeframe)
        model      = loader.load(model_name)

        if model is None:
            raise FileNotFoundError(
                f"No trained model for {symbol}/{timeframe}. "
                f"Run: python scripts/train_model.py "
                f"--symbol {symbol} --timeframe {timeframe}"
            )

        trainer    = Trainer()
        X, y_true  = trainer._extract_X_y(df)
        y_pred     = model.predict(X)
        y_prob     = model.predict_proba(X)

        # Confidence per prediction = max probability
        confidences = y_prob.max(axis=1)

        # ── Extract price series aligned to predictions ───────────────────────
        prices = df["close"].iloc[len(df) - len(y_pred):]

        # ── Run backtest ──────────────────────────────────────────────────────
        backtester = Backtester(
            initial_capital      = initial_capital,
            confidence_threshold = confidence_threshold,
            transaction_cost_pct = transaction_cost_pct,
            slippage_pct         = slippage_pct,
        )
        result = backtester.run(
            prices      = prices,
            signals     = y_pred,
            confidences = confidences,
        )

        elapsed = round(time.time() - start, 2)

        return {
            "status":    "success",
            "symbol":    symbol,
            "timeframe": timeframe,
            "model":     model_name,
            "elapsed_s": elapsed,
            **result,
        }

    except FileNotFoundError as e:
        return {
            "status":    "failed",
            "symbol":    symbol,
            "timeframe": timeframe,
            "error":     str(e),
            "elapsed_s": round(time.time() - start, 2),
        }

    except Exception as e:
        logger.error(
            f"Backtest failed -> {symbol}/{timeframe}: {e}",
            exc_info=True,
        )
        return {
            "status":    "failed",
            "symbol":    symbol,
            "timeframe": timeframe,
            "error":     str(e),
            "elapsed_s": round(time.time() - start, 2),
        }


def backtest_all_timeframes(
    symbol:          str,
    initial_capital: float = 100_000.0,
    **kwargs,
) -> dict:
    """Run backtest for a single symbol across all timeframes."""
    results = {}
    for timeframe in TIMEFRAMES:
        results[timeframe] = backtest_single(
            symbol          = symbol,
            timeframe       = timeframe,
            initial_capital = initial_capital,
            **kwargs,
        )
    return results


def backtest_all_symbols(
    timeframe:       str,
    initial_capital: float = 100_000.0,
    **kwargs,
) -> dict:
    """Run backtest for all market symbols for a single timeframe."""
    symbols = get_symbols()
    results = {}
    for symbol in symbols:
        results[symbol] = backtest_single(
            symbol          = symbol,
            timeframe       = timeframe,
            initial_capital = initial_capital,
            **kwargs,
        )
    return results


def backtest_all(
    initial_capital: float = 100_000.0,
    **kwargs,
) -> dict:
    """Run backtest for all symbols × all timeframes."""
    symbols = get_symbols()
    results = {}
    for symbol in symbols:
        results[symbol] = backtest_all_timeframes(
            symbol          = symbol,
            initial_capital = initial_capital,
            **kwargs,
        )
    return results


# ─── Output Helpers ───────────────────────────────────────────────────────────

def _return_icon(pct: float) -> str:
    if pct > 5:   return "🚀"
    if pct > 0:   return "✅"
    if pct == 0:  return "➖"
    return "🔻"


def _alpha_icon(alpha: float) -> str:
    if alpha > 0:  return "⬆️ "
    if alpha < 0:  return "⬇️ "
    return "➖"


def _print_result(result: dict) -> None:
    if result.get("status") == "success":
        ret    = result["total_return_pct"]
        bh     = result["buy_hold_return_pct"]
        alpha  = result["alpha_pct"]
        sharpe = result["sharpe_ratio"]
        dd     = result["max_drawdown_pct"]
        wr     = result["win_rate_pct"]

        print(
            f"  {_return_icon(ret)} "
            f"{result['symbol']:20s} | "
            f"{result['timeframe']:12s} | "
            f"return={ret:+.2f}%  "
            f"B&H={bh:+.2f}%  "
            f"alpha={_alpha_icon(alpha)}{alpha:+.2f}%  "
            f"sharpe={sharpe:.2f}  "
            f"DD={dd:.2f}%  "
            f"WR={wr:.1f}%  "
            f"({result['elapsed_s']}s)"
        )
    else:
        print(
            f"  ❌ {result.get('symbol', '?'):20s} | "
            f"{result.get('timeframe', '?'):12s} | "
            f"ERROR: {result.get('error', 'unknown')}"
        )


def _print_summary(results: list[dict], initial_capital: float) -> None:
    valid   = [r for r in results if r.get("status") == "success"]
    failed  = [r for r in results if r.get("status") == "failed"]
    total_t = sum(r.get("elapsed_s", 0) for r in results)

    if not valid:
        print(f"\n  No successful backtests to summarize.\n")
        return

    avg_return  = sum(r["total_return_pct"]    for r in valid) / len(valid)
    avg_bh      = sum(r["buy_hold_return_pct"] for r in valid) / len(valid)
    avg_alpha   = sum(r["alpha_pct"]           for r in valid) / len(valid)
    avg_sharpe  = sum(r["sharpe_ratio"]        for r in valid) / len(valid)
    avg_dd      = sum(r["max_drawdown_pct"]    for r in valid) / len(valid)
    avg_wr      = sum(r["win_rate_pct"]        for r in valid) / len(valid)
    profitable  = sum(1 for r in valid if r["total_return_pct"] > 0)
    beat_bh     = sum(1 for r in valid if r["alpha_pct"] > 0)

    print(f"\n{'═'*80}")
    print(f"  Backtest Summary")
    print(f"{'─'*80}")
    print(f"  Initial Capital : ₹{initial_capital:,.0f}")
    print(f"  Total           : {len(results)}  ✅ Success: {len(valid)}  ❌ Failed: {len(failed)}")
    print(f"  Profitable      : {profitable}/{len(valid)}")
    print(f"  Beat Buy & Hold : {beat_bh}/{len(valid)}")
    print(f"{'─'*80}")
    print(f"  Avg Return      : {avg_return:+.2f}%")
    print(f"  Avg B&H Return  : {avg_bh:+.2f}%")
    print(f"  Avg Alpha       : {avg_alpha:+.2f}%")
    print(f"  Avg Sharpe      : {avg_sharpe:.4f}")
    print(f"  Avg Max DD      : {avg_dd:.2f}%")
    print(f"  Avg Win Rate    : {avg_wr:.1f}%")
    print(f"  Total Time      : {round(total_t, 2)}s")
    print(f"{'═'*80}\n")


def _print_leaderboard(results: list[dict]) -> None:
    """Print top performers ranked by total return."""
    valid = [r for r in results if r.get("status") == "success"]
    if not valid:
        return

    ranked = sorted(valid, key=lambda r: r["total_return_pct"], reverse=True)

    print(f"\n{'─'*80}")
    print(f"  🏆 Leaderboard — Ranked by Total Return")
    print(f"{'─'*80}")
    print(
        f"  {'#':<4} {'Symbol':<20} {'TF':<12} "
        f"{'Return':>8} {'Alpha':>8} {'Sharpe':>8} {'WinRate':>8}"
    )
    print(f"{'─'*80}")

    for i, r in enumerate(ranked, 1):
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(i, f"  {i}.")
        print(
            f"  {medal:<4} {r['symbol']:<20} {r['timeframe']:<12} "
            f"{r['total_return_pct']:>+7.2f}%"
            f"{r['alpha_pct']:>+8.2f}%"
            f"{r['sharpe_ratio']:>8.2f}"
            f"{r['win_rate_pct']:>7.1f}%"
        )

    print(f"{'─'*80}\n")


def _save_results(results: list[dict], label: str) -> Path:
    """Save backtest results to JSON."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts       = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = OUTPUT_DIR / f"backtest_{label}_{ts}.json"

    market_cfg = get_market_config()
    output = {
        "meta": {
            "market":       get_active_market_name(),
            "currency":     market_cfg.get("currency", "INR"),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total":        len(results),
            "success":      sum(1 for r in results if r.get("status") == "success"),
        },
        "results": [
            # Exclude verbose trade_log from saved summary
            {k: v for k, v in r.items() if k != "trade_log"}
            for r in results
        ],
    }

    with open(filename, "w") as f:
        json.dump(output, f, indent=2, default=str)

    return filename


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run backtesting for market prediction models",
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
        help="Backtest all symbols in market config",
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
        help="Backtest across all timeframes",
    )

    # ── Backtest Options ──────────────────────────────────────────────────────
    parser.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Initial capital in INR (default: 100,000)",
    )
    parser.add_argument(
        "--cost",
        type=float,
        default=0.001,
        help="Transaction cost as decimal (default: 0.001 = 0.1%%)",
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=0.0005,
        help="Slippage as decimal (default: 0.0005 = 0.05%%)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.55,
        help="Min confidence to act on signal (default: 0.55)",
    )

    # ── Output Options ────────────────────────────────────────────────────────
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save results to outputs/backtests/",
    )
    parser.add_argument(
        "--leaderboard",
        action="store_true",
        help="Print leaderboard ranked by total return",
    )
    parser.add_argument(
        "--filter-profit",
        action="store_true",
        help="Only show profitable strategies",
    )

    args = parser.parse_args()

    # ── Validate ──────────────────────────────────────────────────────────────
    if not args.symbol and not args.all_symbols:
        parser.error("Provide --symbol SYMBOL or --all-symbols")
    if not args.timeframe and not args.all_timeframes:
        parser.error("Provide --timeframe TIMEFRAME or --all-timeframes")

    # ── Header ────────────────────────────────────────────────────────────────
    market_cfg = get_market_config()
    currency   = market_cfg.get("currency", "INR")

    print(f"\n{'═'*80}")
    print(f"  AI Market Predictor — Backtesting")
    print(f"  Market    : {get_active_market_name().upper()} ({market_cfg.get('name', '')})")
    print(f"  Capital   : {currency} {args.capital:,.0f}")
    print(f"  Cost      : {args.cost*100:.2f}%  Slippage: {args.slippage*100:.3f}%")
    print(f"  Min Conf  : {args.min_confidence}")
    print(f"{'═'*80}\n")

    # ── Run backtests ─────────────────────────────────────────────────────────
    all_results = []
    symbols     = get_symbols() if args.all_symbols   else [args.symbol]
    timeframes  = TIMEFRAMES   if args.all_timeframes else [args.timeframe]

    backtest_kwargs = {
        "initial_capital":      args.capital,
        "confidence_threshold": args.min_confidence,
        "transaction_cost_pct": args.cost,
        "slippage_pct":         args.slippage,
    }

    for symbol in symbols:
        for timeframe in timeframes:
            result = backtest_single(
                symbol    = symbol,
                timeframe = timeframe,
                **backtest_kwargs,
            )
            all_results.append(result)

            # Apply profit filter
            if args.filter_profit:
                if result.get("status") != "success":
                    continue
                if result.get("total_return_pct", 0) <= 0:
                    continue

            _print_result(result)

    # ── Leaderboard ───────────────────────────────────────────────────────────
    if args.leaderboard:
        _print_leaderboard(all_results)

    # ── Summary ───────────────────────────────────────────────────────────────
    _print_summary(all_results, args.capital)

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
