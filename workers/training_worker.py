from celery.utils.log import get_task_logger
from workers.pipeline_worker import celery_app

logger = get_task_logger(__name__)


# ─── Training Tasks ───────────────────────────────────────────────────────────

@celery_app.task(
    bind                = True,
    name                = "workers.training_worker.train_symbol",
    max_retries         = 2,
    default_retry_delay = 120,
    queue               = "training",
    time_limit          = 3600,
    soft_time_limit     = 3300,
)
def train_symbol(
    self,
    symbol:     str = None,
    timeframe:  str = "today",
    model_name: str = None,
    run_pipeline_first: bool = False,
    global_mode: bool = False,
    is_shadow: bool = False,
    rolling_window_months: int = None,
) -> dict:
    """
    Full training flow:
      - If global_mode=True or symbol=None: trains on ALL symbols merged (global model)
      - If symbol is provided: trains on single symbol only

    Steps:
      1. Optionally run data pipeline first
      2. Train model (global or single-symbol)
      3. Save metrics to DB
      4. Invalidate model cache so API reloads fresh model
    """
    mode = "GLOBAL" if (global_mode or not symbol) else f"single:{symbol}"
    logger.info(
        f"train_symbol started -> "
        f"mode={mode} "
        f"timeframe={timeframe} "
        f"model={model_name} "
        f"run_pipeline={run_pipeline_first}"
    )

    try:
        # ── 1. Optionally run pipeline first ──────────────────────────────────
        if run_pipeline_first:
            from data_pipeline.pipeline import DataPipeline
            pipeline = DataPipeline(timeframe=timeframe)
            if symbol and not global_mode:
                logger.info(f"Running pipeline before training -> {symbol}/{timeframe}")
                pipeline.run_for_symbol(symbol=symbol, use_cache=False)
            else:
                logger.info(f"Running pipeline for ALL symbols before global training")
                pipeline.run(use_cache=False)
            logger.info(f"Pipeline done -> proceeding to training")

        # ── 2. Train ──────────────────────────────────────────────────────────
        from models.training.train import train_for_timeframe

        train_symbol_arg = symbol if (symbol and not global_mode) else None
        report = train_for_timeframe(
            timeframe  = timeframe,
            symbol     = train_symbol_arg,
            model_name = model_name,
            is_shadow  = is_shadow,
            rolling_window_months = rolling_window_months,
        )

        # ── 3. Save metrics ───────────────────────────────────────────────────
        _save_metrics(report)

        # ── 4. Invalidate model cache ─────────────────────────────────────────
        _invalidate_model_cache(timeframe)

        result = {
            "status":     "success",
            "mode":       mode,
            "timeframe":  timeframe,
            "model":      report["model_name"],
            "accuracy":   report["test_metrics"]["accuracy"],
            "auc":        report["test_metrics"]["auc"],
            "f1":         report["test_metrics"]["f1"],
            "model_path": report["model_path"],
            "train_time": report["train_time_s"],
        }

        logger.info(f"train_symbol complete -> {result}")
        return result

    except Exception as exc:
        logger.error(
            f"train_symbol failed -> "
            f"mode={mode} timeframe={timeframe}: {exc}",
            exc_info=True,
        )
        raise self.retry(exc=exc)


@celery_app.task(
    bind        = True,
    name        = "workers.training_worker.train_all_timeframes",
    max_retries = 1,
    queue       = "training",
)
def train_all_timeframes(
    self,
    symbol:             str,
    run_pipeline_first: bool = False,
    is_shadow:          bool = False,
    rolling_window_months: int = None,
) -> dict:
    """
    Train all timeframes for a single symbol sequentially.
    Each timeframe is trained one after another in the same task
    to avoid model file conflicts.
    """
    from app.core.constants import TIMEFRAMES

    logger.info(f"train_all_timeframes -> symbol={symbol}")

    results = {}
    for timeframe in TIMEFRAMES:
        try:
            logger.info(f"Training -> symbol={symbol} timeframe={timeframe}")
            result = train_symbol(
                symbol             = symbol,
                timeframe          = timeframe,
                run_pipeline_first = run_pipeline_first,
                is_shadow          = is_shadow,
                rolling_window_months = rolling_window_months,
            )
            results[timeframe] = result

        except Exception as e:
            logger.error(
                f"Training failed -> "
                f"symbol={symbol} timeframe={timeframe}: {e}"
            )
            results[timeframe] = {
                "status":    "failed",
                "symbol":    symbol,
                "timeframe": timeframe,
                "error":     str(e),
            }

    success = sum(1 for r in results.values() if r.get("status") == "success")
    logger.info(
        f"train_all_timeframes complete -> "
        f"symbol={symbol} "
        f"success={success}/{len(TIMEFRAMES)}"
    )

    return {
        "symbol":  symbol,
        "results": results,
        "success": success,
        "total":   len(TIMEFRAMES),
    }


@celery_app.task(
    bind        = True,
    name        = "workers.training_worker.train_all_symbols",
    max_retries = 1,
    queue       = "training",
    time_limit  = 7200,
)
def train_all_symbols(
    self,
    timeframe:          str,
    run_pipeline_first: bool = False,
    is_shadow:          bool = False,
    rolling_window_months: int = None,
) -> dict:
    """
    Train a GLOBAL model for the given timeframe.
    Uses all symbols merged into one dataset so the model
    learns cross-stock patterns with symbol_id and sector_id.
    """
    logger.info(
        f"train_all_symbols (GLOBAL) -> "
        f"timeframe={timeframe} "
        f"run_pipeline={run_pipeline_first}"
    )

    task = train_symbol.apply_async(
        kwargs = {
            "symbol":             None,
            "timeframe":          timeframe,
            "run_pipeline_first": run_pipeline_first,
            "global_mode":        True,
            "is_shadow":          is_shadow,
            "rolling_window_months": rolling_window_months,
        },
        queue = "training",
    )
    logger.info(f"Spawned global train task -> timeframe={timeframe} id={task.id}")

    return {
        "status":    "dispatched",
        "mode":      "global",
        "timeframe": timeframe,
        "task_id":   task.id,
    }


@celery_app.task(
    bind        = True,
    name        = "workers.training_worker.run_cross_validation",
    max_retries = 1,
    queue       = "training",
    time_limit  = 7200,        # 2 hour hard limit for CV
)
def run_cross_validation(
    self,
    symbol:     str,
    timeframe:  str,
    model_name: str = None,
    n_splits:   int = 5,
) -> dict:
    """
    Run walk-forward cross-validation for a symbol + timeframe.
    Results saved to DB as model metrics.
    """
    logger.info(
        f"CV task started -> "
        f"symbol={symbol} "
        f"timeframe={timeframe} "
        f"n_splits={n_splits}"
    )

    try:
        from app.core.config import get_model_for_timeframe
        from models.training.cross_validation import TimeSeriesCrossValidator

        resolved_model = model_name or get_model_for_timeframe(timeframe)
        validator      = TimeSeriesCrossValidator(n_splits=n_splits)

        cv_results = validator.validate_from_dataset(
            model_name = resolved_model,
            timeframe  = timeframe,
            symbol     = symbol,
        )

        # Save CV metrics to DB
        _save_cv_metrics(symbol, timeframe, resolved_model, cv_results)

        logger.info(
            f"CV complete -> "
            f"mean_auc={cv_results.get('mean_auc')} "
            f"mean_acc={cv_results.get('mean_accuracy')}"
        )

        return {
            "status":        "success",
            "symbol":        symbol,
            "timeframe":     timeframe,
            "model":         resolved_model,
            "mean_auc":      cv_results.get("mean_auc"),
            "mean_accuracy": cv_results.get("mean_accuracy"),
            "mean_f1":       cv_results.get("mean_f1"),
            "std_auc":       cv_results.get("std_auc"),
            "n_folds":       cv_results.get("n_folds"),
            "valid_folds":   cv_results.get("valid_folds"),
        }

    except Exception as exc:
        logger.error(f"CV failed -> {symbol}/{timeframe}: {exc}", exc_info=True)
        raise self.retry(exc=exc)


@celery_app.task(
    bind        = True,
    name        = "workers.training_worker.run_hyperparameter_tuning",
    max_retries = 1,
    queue       = "training",
    time_limit  = 7200,
)
def run_hyperparameter_tuning(
    self,
    symbol:     str,
    timeframe:  str,
    model_name: str = None,
    max_combinations: int = 20,
) -> dict:
    """
    Run hyperparameter grid search for a symbol + timeframe.
    Best params saved to models/saved/{timeframe}/{model}_best_params.json
    """
    logger.info(
        f"Hyperparameter tuning started -> "
        f"symbol={symbol} "
        f"timeframe={timeframe} "
        f"max_combos={max_combinations}"
    )

    try:
        from app.core.config import get_model_for_timeframe
        from app.core.constants import MODEL_XGBOOST, MODEL_LSTM
        from data_pipeline.pipeline import DataPipeline
        from models.base.trainer import Trainer
        from models.training.hyperparameter_tuning import HyperparameterTuner

        resolved_model = model_name or get_model_for_timeframe(timeframe)

        # Load dataset
        pipeline = DataPipeline(timeframe=timeframe)
        df       = pipeline.load_dataset(symbol)

        if df is None or df.empty:
            raise FileNotFoundError(
                f"No dataset for {symbol}/{timeframe}. "
                f"Run pipeline first."
            )

        trainer = Trainer()
        X, y    = trainer._extract_X_y(df)

        # Build sequences for LSTM
        if resolved_model == MODEL_LSTM:
            from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures
            from app.core.config import get_model_params
            params  = get_model_params(resolved_model)
            seq_len = params.get("sequence_length", 60)
            tf      = TimeframeFeatures()
            X, y    = tf.build_sequences(df, sequence_length=seq_len)

        tuner = HyperparameterTuner(timeframe=timeframe)

        if resolved_model == MODEL_XGBOOST:
            result = tuner.tune_xgboost(X, y, max_combinations=max_combinations)
        elif resolved_model == MODEL_LSTM:
            result = tuner.tune_lstm(X, y, max_combinations=max_combinations)
        else:
            raise ValueError(f"Tuning not supported for {resolved_model}")

        logger.info(
            f"Tuning complete -> "
            f"best_auc={result['best_val_auc']} "
            f"best_params={result['best_params']}"
        )

        return {
            "status":        "success",
            "symbol":        symbol,
            "timeframe":     timeframe,
            "model":         resolved_model,
            "best_params":   result["best_params"],
            "best_val_auc":  result["best_val_auc"],
            "total_combos":  result["total_combos"],
            "saved_to":      result["saved_to"],
        }

    except Exception as exc:
        logger.error(f"Tuning failed -> {symbol}/{timeframe}: {exc}", exc_info=True)
        raise self.retry(exc=exc)


# ─── Private Helpers ──────────────────────────────────────────────────────────

def _save_metrics(report: dict) -> None:
    """Persist training metrics to DB (non-critical)."""
    try:
        from app.dependencies.container import get_database
        db = get_database()
        db.save_model_metrics({
            "model_name":    report["model_name"],
            "timeframe":     report["timeframe"],
            "train_samples": report["train_samples"],
            "test_samples":  report["test_samples"],
            **report["test_metrics"],
        })
    except Exception as e:
        logger.warning(f"Failed to save metrics: {e}")


def _save_cv_metrics(
    symbol:     str,
    timeframe:  str,
    model_name: str,
    cv_results: dict,
) -> None:
    """Persist CV metrics to DB (non-critical)."""
    try:
        from app.dependencies.container import get_database
        db = get_database()
        db.save_model_metrics({
            "model_name": model_name,
            "timeframe":  timeframe,
            "accuracy":   cv_results.get("mean_accuracy"),
            "f1":         cv_results.get("mean_f1"),
            "auc":        cv_results.get("mean_auc"),
        })
    except Exception as e:
        logger.warning(f"Failed to save CV metrics: {e}")


def _invalidate_model_cache(timeframe: str) -> None:
    """
    Clear in-memory model cache after retraining
    so the API reloads the fresh model on next request.
    """
    try:
        from app.dependencies.container import get_prediction_service
        svc = get_prediction_service()
        svc.model_loader.invalidate(timeframe)
        logger.info(f"Model cache invalidated -> timeframe={timeframe}")
    except Exception as e:
        logger.warning(f"Failed to invalidate model cache: {e}")
