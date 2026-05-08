#!/usr/bin/env python3
"""
Train market prediction models.

Usage:
    # GLOBAL model (recommended) — trains on ALL symbols merged
    python scripts/train_model.py --global --timeframe today
    python scripts/train_model.py --global --all-timeframes

    # Single symbol, single timeframe
    python scripts/train_model.py --symbol RELIANCE.NS --timeframe today

    # Single symbol, all timeframes
    python scripts/train_model.py --symbol TCS.NS --all-timeframes

    # Override model
    python scripts/train_model.py --global --timeframe today --model xgboost

    # Run pipeline first, then train
    python scripts/train_model.py --global --timeframe today --run-pipeline

    # Async via Celery
    python scripts/train_model.py --global --timeframe today --async
"""

import argparse
import sys
import time
from pathlib import Path

# ── Ensure project root is in path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import get_symbols, get_active_market_name
from app.core.constants import (
    TIMEFRAMES,
    MODEL_XGBOOST,
    MODEL_LSTM,
    MODEL_TRANSFORMER,
    MODEL_ENSEMBLE,
)
from app.core.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_MODELS = [MODEL_XGBOOST, MODEL_LSTM, MODEL_TRANSFORMER, MODEL_ENSEMBLE]


# ─── Core Functions ───────────────────────────────────────────────────────────

def train_single(
    symbol:             str  = None,
    timeframe:          str  = "today",
    model_name:         str  = None,
    run_pipeline_first: bool = False,
) -> dict:
    """Train model — global (symbol=None) or single-symbol."""
    from models.training.train import train_for_timeframe

    mode = "GLOBAL" if not symbol else f"single:{symbol}"
    logger.info(
        f"Training -> "
        f"mode={mode} "
        f"timeframe={timeframe} "
        f"model={model_name or 'auto'}"
    )
    start = time.time()

    try:
        # ── Optionally run pipeline first ─────────────────────────────────────
        if run_pipeline_first:
            logger.info(f"Running pipeline first -> {symbol or 'GLOBAL'}/{timeframe}")
            from data_pipeline.pipeline import DataPipeline
            pipeline = DataPipeline(timeframe=timeframe)
            if symbol:
                pipeline.run_for_symbol(symbol=symbol, use_cache=False)
            else:
                pipeline.run(use_cache=False)

        # ── Train ─────────────────────────────────────────────────────────────
        report  = train_for_timeframe(
            timeframe  = timeframe,
            symbol     = symbol,
            model_name = model_name,
        )
        elapsed = round(time.time() - start, 2)

        result = {
            "status":     "success",
            "symbol":     symbol or "GLOBAL",
            "timeframe":  timeframe,
            "model":      report["model_name"],
            "accuracy":   report["test_metrics"]["accuracy"],
            "auc":        report["test_metrics"]["auc"],
            "f1":         report["test_metrics"]["f1"],
            "model_path": report["model_path"],
            "elapsed_s":  elapsed,
        }

        # ── Save metrics to DB ────────────────────────────────────────────────
        _save_metrics_to_db(report)

        logger.info(f"Training done -> {result}")
        return result

    except FileNotFoundError as e:
        elapsed = round(time.time() - start, 2)
        logger.error(f"Dataset not found -> {symbol or 'GLOBAL'}/{timeframe}: {e}")
        return {
            "status":    "failed",
            "symbol":    symbol or "GLOBAL",
            "timeframe": timeframe,
            "error":     f"Dataset not found. Run pipeline first: "
                         f"python scripts/run_pipeline.py "
                         f"--symbol {symbol} --timeframe {timeframe}",
            "elapsed_s": elapsed,
        }

    except Exception as e:
        elapsed = round(time.time() - start, 2)
        logger.error(
            f"Training failed -> {symbol or 'GLOBAL'}/{timeframe}: {e}",
            exc_info=True,
        )
        return {
            "status":    "failed",
            "symbol":    symbol or "GLOBAL",
            "timeframe": timeframe,
            "error":     str(e),
            "elapsed_s": elapsed,
        }


def train_all_timeframes(
    symbol:             str,
    model_name:         str  = None,
    run_pipeline_first: bool = False,
) -> dict:
    """Train all timeframes for a single symbol."""
    results = {}
    for timeframe in TIMEFRAMES:
        results[timeframe] = train_single(
            symbol             = symbol,
            timeframe          = timeframe,
            model_name         = model_name,
            run_pipeline_first = run_pipeline_first,
        )
    return results


def train_all_symbols(
    timeframe:          str,
    model_name:         str  = None,
    run_pipeline_first: bool = False,
) -> dict:
    """
    Train a GLOBAL model for the given timeframe.
    All symbols are merged into one dataset.
    """
    return {
        "global": train_single(
            symbol             = None,
            timeframe          = timeframe,
            model_name         = model_name,
            run_pipeline_first = run_pipeline_first,
        )
    }


def train_all(
    model_name:         str  = None,
    run_pipeline_first: bool = False,
) -> dict:
    """Train GLOBAL models for all timeframes."""
    results = {}
    for tf in TIMEFRAMES:
        results[tf] = train_single(
            symbol             = None,
            timeframe          = tf,
            model_name         = model_name,
            run_pipeline_first = run_pipeline_first,
        )
    return results


# ─── CV & Tuning ──────────────────────────────────────────────────────────────

def run_cv(
    symbol:     str,
    timeframe:  str,
    model_name: str = None,
    n_splits:   int = 5,
) -> dict:
    """Run walk-forward cross-validation."""
    from app.core.config import get_model_for_timeframe
    from models.training.cross_validation import TimeSeriesCrossValidator

    resolved = model_name or get_model_for_timeframe(timeframe)
    logger.info(f"CV -> {symbol}/{timeframe} model={resolved} splits={n_splits}")

    start     = time.time()
    validator = TimeSeriesCrossValidator(n_splits=n_splits)
    results   = validator.validate_from_dataset(
        model_name = resolved,
        timeframe  = timeframe,
        symbol     = symbol,
    )
    elapsed = round(time.time() - start, 2)

    return {
        "status":        "success",
        "symbol":        symbol,
        "timeframe":     timeframe,
        "model":         resolved,
        "mean_auc":      results.get("mean_auc"),
        "mean_accuracy": results.get("mean_accuracy"),
        "mean_f1":       results.get("mean_f1"),
        "std_auc":       results.get("std_auc"),
        "n_folds":       results.get("n_folds"),
        "elapsed_s":     elapsed,
    }


def run_tuning(
    symbol:           str,
    timeframe:        str,
    model_name:       str = None,
    max_combinations: int = 20,
) -> dict:
    """Run hyperparameter grid search."""
    from app.core.config import get_model_for_timeframe
    from app.core.constants import MODEL_XGBOOST, MODEL_LSTM
    from data_pipeline.pipeline import DataPipeline
    from models.base.trainer import Trainer
    from models.training.hyperparameter_tuning import HyperparameterTuner

    resolved = model_name or get_model_for_timeframe(timeframe)

    if resolved not in (MODEL_XGBOOST, MODEL_LSTM):
        print(f"  ⚠️  Tuning only supported for xgboost + lstm. Got: {resolved}")
        return {"status": "skipped", "reason": f"Tuning not supported for {resolved}"}

    logger.info(f"Tuning -> {symbol}/{timeframe} model={resolved} combos={max_combinations}")
    start = time.time()

    pipeline = DataPipeline(timeframe=timeframe)
    df       = pipeline.load_dataset(symbol)

    if df is None or df.empty:
        return {
            "status": "failed",
            "error":  f"No dataset for {symbol}/{timeframe}. Run pipeline first.",
        }

    trainer = Trainer()
    X, y    = trainer._extract_X_y(df)

    if resolved == MODEL_LSTM:
        from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures
        from app.core.config import get_model_params
        params  = get_model_params(resolved)
        seq_len = params.get("sequence_length", 60)
        X, y    = TimeframeFeatures().build_sequences(df, sequence_length=seq_len)

    tuner   = HyperparameterTuner(timeframe=timeframe)
    result  = (
        tuner.tune_xgboost(X, y, max_combinations=max_combinations)
        if resolved == MODEL_XGBOOST
        else tuner.tune_lstm(X, y, max_combinations=max_combinations)
    )
    elapsed = round(time.time() - start, 2)

    return {
        "status":        "success",
        "symbol":        symbol,
        "timeframe":     timeframe,
        "model":         resolved,
        "best_params":   result["best_params"],
        "best_val_auc":  result["best_val_auc"],
        "total_combos":  result["total_combos"],
        "saved_to":      result["saved_to"],
        "elapsed_s":     elapsed,
    }


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _save_metrics_to_db(report: dict) -> None:
    """Persist training metrics to DB (non-critical)."""
    try:
        from storage.database import Database
        db = Database()
        db.connect()
        db.save_model_metrics({
            "model_name":    report["model_name"],
            "timeframe":     report["timeframe"],
            "train_samples": report.get("train_samples"),
            "test_samples":  report.get("test_samples"),
            **report["test_metrics"],
        })
    except Exception as e:
        logger.warning(f"Failed to save metrics to DB: {e}")


def _print_result(result: dict, indent: int = 0) -> None:
    pad = " " * indent
    if result.get("status") == "success":
        print(
            f"{pad}[OK] {result['symbol']:20s} | "
            f"{result['timeframe']:12s} | "
            f"model={result['model']:12s} | "
            f"acc={result['accuracy']:.4f} | "
            f"auc={result['auc']:.4f} | "
            f"f1={result['f1']:.4f} | "
            f"{result['elapsed_s']}s"
        )
    elif result.get("status") == "skipped":
        print(f"{pad}[SKIP] Skipped -> {result.get('reason')}")
    else:
        print(
            f"{pad}[ERR] {result.get('symbol', '?'):20s} | "
            f"{result.get('timeframe', '?'):12s} | "
            f"ERROR: {result.get('error', 'unknown')}"
        )


def _print_summary(results: list[dict]) -> None:
    valid   = [r for r in results if r.get("status") != "skipped"]
    success = sum(1 for r in valid if r.get("status") == "success")
    failed  = len(valid) - success
    total_t = sum(r.get("elapsed_s", 0) for r in results)

    if success:
        avg_acc = sum(r["accuracy"] for r in valid if r.get("status") == "success") / success
        avg_auc = sum(r["auc"]      for r in valid if r.get("status") == "success") / success
    else:
        avg_acc = avg_auc = 0.0

    print(f"\n{'='*70}")
    print(f"  Summary")
    print(f"{'-'*70}")
    print(f"  Total     : {len(valid)}")
    print(f"  Success   : {success}")
    print(f"  Failed    : {failed}")
    print(f"  Avg Acc   : {avg_acc:.4f}")
    print(f"  Avg AUC   : {avg_auc:.4f}")
    print(f"  Total Time: {round(total_t, 2)}s")
    print(f"{'='*70}\n")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train market prediction models",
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
        help="Train global model using all symbols (same as --global)",
    )
    target.add_argument(
        "--global",
        dest="global_mode",
        action="store_true",
        help="Train global model using ALL symbols merged",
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
        help="Train for all timeframes",
    )

    # ── Options ───────────────────────────────────────────────────────────────
    parser.add_argument(
        "--model",
        type=str,
        choices=SUPPORTED_MODELS,
        default=None,
        help="Override model (default: auto from config)",
    )
    parser.add_argument(
        "--run-pipeline",
        action="store_true",
        help="Run data pipeline before training",
    )
    parser.add_argument(
        "--cv",
        action="store_true",
        help="Run walk-forward cross-validation instead of training",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=5,
        help="Number of CV folds (default: 5)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run hyperparameter grid search instead of training",
    )
    parser.add_argument(
        "--tune-combos",
        type=int,
        default=20,
        help="Max hyperparameter combinations to test (default: 20)",
    )
    parser.add_argument(
        "--async",
        dest="use_async",
        action="store_true",
        help="Dispatch via Celery workers (async mode)",
    )

    args = parser.parse_args()

    # ── Validate ──────────────────────────────────────────────────────────────
    if not args.symbol and not args.all_symbols and not args.global_mode:
        parser.error("Provide --symbol SYMBOL, --all-symbols, or --global")
    if not args.timeframe and not args.all_timeframes:
        parser.error("Provide --timeframe TIMEFRAME or --all-timeframes")
    if args.cv and args.tune:
        parser.error("--cv and --tune are mutually exclusive")

    # ── Header ────────────────────────────────────────────────────────────────
    mode = "CV" if args.cv else "Tuning" if args.tune else "Training"
    print(f"\n{'='*70}")
    print(f"  AI Market Predictor --- {mode}")
    print(f"  Market  : {get_active_market_name().upper()}")
    print(f"  Mode    : {'async (Celery)' if args.use_async else 'sync'}")
    if args.model:
        print(f"  Model   : {args.model} (override)")
    print(f"{'='*70}\n")

    # ── Async via Celery ──────────────────────────────────────────────────────
    if args.use_async:
        from workers.training_worker import (
            train_symbol, train_all_timeframes as worker_train_all_tf,
            train_all_symbols as worker_train_all_sym,
            run_cross_validation, run_hyperparameter_tuning,
        )

        task_fn = run_cross_validation if args.cv else (
            run_hyperparameter_tuning if args.tune else train_symbol
        )

        symbols   = get_symbols() if args.all_symbols else [args.symbol]
        timeframes = TIMEFRAMES if args.all_timeframes else [args.timeframe]

        for symbol in symbols:
            for tf in timeframes:
                task = task_fn.apply_async(
                    kwargs = {
                        "symbol":    symbol,
                        "timeframe": tf,
                        **({"model_name": args.model} if args.model else {}),
                        **({"n_splits": args.cv_splits} if args.cv else {}),
                        **({"max_combinations": args.tune_combos} if args.tune else {}),
                    },
                    queue = "training",
                )
                print(f"  Dispatched -> {symbol}/{tf} task_id={task.id}")

        print(f"\n  Monitor: celery -A workers.pipeline_worker flower\n")
        return

    # ── Sync execution ────────────────────────────────────────────────────────
    all_results = []

    # Determine symbol: None for global mode
    is_global  = args.all_symbols or args.global_mode
    symbols    = [None] if is_global else [args.symbol]
    timeframes = TIMEFRAMES if args.all_timeframes else [args.timeframe]

    for symbol in symbols:
        for timeframe in timeframes:

            if args.cv:
                result = run_cv(
                    symbol     = symbol,
                    timeframe  = timeframe,
                    model_name = args.model,
                    n_splits   = args.cv_splits,
                )
                if result.get("status") == "success":
                    print(
                        f"  ✅ {symbol:20s} | {timeframe:12s} | "
                        f"mean_auc={result['mean_auc']} "
                        f"mean_acc={result['mean_accuracy']} "
                        f"({result['elapsed_s']}s)"
                    )
                else:
                    print(f"  ❌ {symbol} | {timeframe} | {result.get('error')}")

            elif args.tune:
                result = run_tuning(
                    symbol           = symbol,
                    timeframe        = timeframe,
                    model_name       = args.model,
                    max_combinations = args.tune_combos,
                )
                if result.get("status") == "success":
                    print(
                        f"  ✅ {symbol:20s} | {timeframe:12s} | "
                        f"best_auc={result['best_val_auc']} "
                        f"params={result['best_params']}"
                    )
                elif result.get("status") == "skipped":
                    print(f"  ⏭️  {symbol} | {timeframe} | {result.get('reason')}")
                else:
                    print(f"  ❌ {symbol} | {timeframe} | {result.get('error')}")

            else:
                result = train_single(
                    symbol             = symbol,
                    timeframe          = timeframe,
                    model_name         = args.model,
                    run_pipeline_first = args.run_pipeline,
                )
                _print_result(result)

            all_results.append(result)

    # Only print summary for training mode
    if not args.cv and not args.tune:
        _print_summary([r for r in all_results if "accuracy" in r])


if __name__ == "__main__":
    main()
