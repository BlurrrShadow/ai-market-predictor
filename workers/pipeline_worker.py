from celery import Celery
from celery.utils.log import get_task_logger

from app.core.config import EnvConfig
from app.core.constants import TIMEFRAMES

logger = get_task_logger(__name__)

# ─── Celery App ───────────────────────────────────────────────────────────────

celery_app = Celery(
    "market_predictor",
    broker  = EnvConfig.REDIS_URL,
    backend = EnvConfig.REDIS_URL,
)

celery_app.conf.update(
    # ── Serialization ─────────────────────────────────────────────────────────
    task_serializer          = "json",
    result_serializer        = "json",
    accept_content           = ["json"],

    # ── Timezone ──────────────────────────────────────────────────────────────
    timezone                 = "UTC",
    enable_utc               = True,

    # ── Task behavior ─────────────────────────────────────────────────────────
    task_track_started       = True,
    task_acks_late           = True,       # ack after task completes, not before
    task_reject_on_worker_lost = True,     # requeue if worker dies mid-task
    worker_prefetch_multiplier = 1,        # one task at a time (heavy ML jobs)

    # ── Results ───────────────────────────────────────────────────────────────
    result_expires           = 3600,       # keep results for 1 hour
    result_persistent        = True,

    # ── Queues ────────────────────────────────────────────────────────────────
    task_default_queue       = "default",
    task_queues              = {
        "pipeline": {"exchange": "pipeline", "routing_key": "pipeline"},
        "training": {"exchange": "training", "routing_key": "training"},
        "default":  {"exchange": "default",  "routing_key": "default"},
    },
    task_routes = {
        "workers.pipeline_worker.run_pipeline":      {"queue": "pipeline"},
        "workers.pipeline_worker.run_pipeline_all":  {"queue": "pipeline"},
        "workers.pipeline_worker.run_training":      {"queue": "training"},
        "workers.pipeline_worker.run_training_all":  {"queue": "training"},
        "workers.pipeline_worker.refresh_cache":     {"queue": "default"},
    },

    # ── Retries ───────────────────────────────────────────────────────────────
    task_max_retries         = 3,
    task_default_retry_delay = 60,         # 60 seconds between retries
)


# ─── Pipeline Tasks ───────────────────────────────────────────────────────────

@celery_app.task(
    bind            = True,
    name            = "workers.pipeline_worker.run_pipeline",
    max_retries     = 3,
    default_retry_delay = 60,
    queue           = "pipeline",
)
def run_pipeline(
    self,
    symbol:    str,
    timeframe: str = "today",
    use_cache: bool = False,
) -> dict:
    """
    Run full data pipeline for a single symbol + timeframe.
    Fetches -> cleans -> engineers features -> saves dataset.
    """
    logger.info(f"Pipeline task started -> symbol={symbol} timeframe={timeframe}")

    try:
        from data_pipeline.pipeline import DataPipeline

        pipeline = DataPipeline(timeframe=timeframe)
        df       = pipeline.run_for_symbol(
            symbol    = symbol,
            use_cache = use_cache,
        )

        result = {
            "status":    "success",
            "symbol":    symbol,
            "timeframe": timeframe,
            "rows":      len(df),
            "cols":      len(df.columns),
        }

        # ── Log to DB ─────────────────────────────────────────────────────────
        _log_pipeline_run(symbol, timeframe, "success", rows_fetched=len(df))

        logger.info(f"Pipeline complete -> {result}")
        return result

    except Exception as exc:
        logger.error(f"Pipeline failed -> symbol={symbol}: {exc}", exc_info=True)
        _log_pipeline_run(symbol, timeframe, "failed", error=str(exc))

        raise self.retry(exc=exc)


@celery_app.task(
    bind        = True,
    name        = "workers.pipeline_worker.run_pipeline_all",
    max_retries = 1,
    queue       = "pipeline",
)
def run_pipeline_all(
    self,
    timeframe: str = "today",
    use_cache: bool = False,
) -> dict:
    """
    Run full data pipeline for ALL symbols in pipeline_config.yaml.
    Spawns individual run_pipeline tasks per symbol.
    """
    from app.core.config import get_fetch_config

    symbols = get_fetch_config().get("symbols", [])
    logger.info(
        f"Pipeline all -> "
        f"timeframe={timeframe} "
        f"symbols={symbols}"
    )

    task_ids = []
    for symbol in symbols:
        task = run_pipeline.apply_async(
            args   = [symbol, timeframe, use_cache],
            queue  = "pipeline",
        )
        task_ids.append({"symbol": symbol, "task_id": task.id})
        logger.info(f"Spawned pipeline task -> symbol={symbol} id={task.id}")

    return {
        "status":    "dispatched",
        "timeframe": timeframe,
        "tasks":     task_ids,
        "count":     len(task_ids),
    }


# ─── Training Tasks ───────────────────────────────────────────────────────────

@celery_app.task(
    bind                = True,
    name                = "workers.pipeline_worker.run_training",
    max_retries         = 2,
    default_retry_delay = 120,
    queue               = "training",
    time_limit          = 3600,        # 1 hour hard limit per training task
    soft_time_limit     = 3300,        # warn at 55 mins
)
def run_training(
    self,
    symbol:     str,
    timeframe:  str,
    model_name: str = None,
) -> dict:
    """
    Train model for a single symbol + timeframe.
    Runs pipeline first if dataset is missing.
    """
    logger.info(
        f"Training task started -> "
        f"symbol={symbol} "
        f"timeframe={timeframe} "
        f"model={model_name}"
    )

    try:
        from models.training.train import train_for_timeframe

        report = train_for_timeframe(
            timeframe  = timeframe,
            symbol     = symbol,
            model_name = model_name,
        )

        # ── Save metrics to DB ────────────────────────────────────────────────
        _save_metrics(report)

        logger.info(
            f"Training complete -> "
            f"symbol={symbol} "
            f"timeframe={timeframe} "
            f"accuracy={report['test_metrics']['accuracy']} "
            f"auc={report['test_metrics']['auc']}"
        )
        return {
            "status":       "success",
            "symbol":       symbol,
            "timeframe":    timeframe,
            "model":        report["model_name"],
            "accuracy":     report["test_metrics"]["accuracy"],
            "auc":          report["test_metrics"]["auc"],
            "model_path":   report["model_path"],
        }

    except Exception as exc:
        logger.error(
            f"Training failed -> symbol={symbol} timeframe={timeframe}: {exc}",
            exc_info=True,
        )
        raise self.retry(exc=exc)


@celery_app.task(
    bind        = True,
    name        = "workers.pipeline_worker.run_training_all",
    max_retries = 1,
    queue       = "training",
)
def run_training_all(
    self,
    timeframe: str,
) -> dict:
    """
    Train models for ALL symbols for a given timeframe.
    Spawns individual run_training tasks per symbol.
    """
    from app.core.config import get_fetch_config

    symbols  = get_fetch_config().get("symbols", [])
    task_ids = []

    for symbol in symbols:
        task = run_training.apply_async(
            args  = [symbol, timeframe],
            queue = "training",
        )
        task_ids.append({"symbol": symbol, "task_id": task.id})
        logger.info(f"Spawned training task -> symbol={symbol} id={task.id}")

    return {
        "status":    "dispatched",
        "timeframe": timeframe,
        "tasks":     task_ids,
        "count":     len(task_ids),
    }


# ─── Cache Tasks ──────────────────────────────────────────────────────────────

@celery_app.task(
    name  = "workers.pipeline_worker.refresh_cache",
    queue = "default",
)
def refresh_cache(
    symbol:    str = None,
    timeframe: str = None,
) -> dict:
    """
    Flush prediction cache.
    If symbol provided -> flush only that symbol.
    If neither -> flush everything.
    """
    from app.dependencies.container import get_cache

    cache = get_cache()

    if symbol:
        deleted = cache.flush_pattern(f"*{symbol.upper()}*")
        logger.info(f"Cache refreshed -> symbol={symbol} deleted={deleted}")
        return {"status": "ok", "symbol": symbol, "deleted": deleted}
    else:
        deleted = cache.flush_all()
        logger.info(f"Full cache flush -> deleted={deleted}")
        return {"status": "ok", "deleted": deleted}


# ─── Private Helpers ──────────────────────────────────────────────────────────

def _log_pipeline_run(
    symbol:    str,
    timeframe: str,
    status:    str,
    rows_fetched: int = 0,
    error:     str = None,
) -> None:
    """Persist pipeline run log to DB (non-critical)."""
    try:
        from app.dependencies.container import get_database
        db = get_database()
        db.save_pipeline_run({
            "symbol":       symbol,
            "timeframe":    timeframe,
            "status":       status,
            "rows_fetched": rows_fetched,
            "error":        error,
        })
    except Exception as e:
        logger.warning(f"Failed to log pipeline run: {e}")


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
        logger.warning(f"Failed to save training metrics: {e}")
