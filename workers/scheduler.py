from celery.schedules import crontab
from celery.utils.log import get_task_logger

from app.core.config import get_market_config, get_market_schedule, get_symbols
from workers.pipeline_worker import celery_app

logger = get_task_logger(__name__)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _parse_crontab(time_str: str) -> crontab:
    """Converts "10:30" -> crontab(hour=10, minute=30)."""
    h, m = time_str.split(":")
    return crontab(hour=int(h), minute=int(m))


def _build_schedule() -> dict:
    """
    Dynamically builds Celery beat schedule from market_config.yaml.
    Switching active_market automatically updates all timings.
    """
    cfg      = get_market_config()
    schedule = cfg.get("schedule", {})

    pipeline_time     = _parse_crontab(schedule["pipeline_trigger_utc"])
    training_time     = _parse_crontab(schedule["training_trigger_utc"])
    cache_flush_time  = _parse_crontab(schedule["cache_flush_utc"])
    pre_market_time   = schedule.get("pre_market_utc")

    weekly_day        = schedule.get("weekly_day",       "monday")
    monthly_day       = schedule.get("monthly_day",      "1")
    quarterly_months  = schedule.get("quarterly_months", "1,4,7,10")

    # Weekly timings — 30 mins after daily pipeline/training
    h_pipe, m_pipe   = schedule["pipeline_trigger_utc"].split(":")
    h_train, m_train = schedule["training_trigger_utc"].split(":")
    
    # Precompute time - 30 mins after training
    h_pre, m_pre = int(h_train), int(m_train) + 30
    if m_pre >= 60:
        h_pre = (h_pre + 1) % 24
        m_pre = m_pre - 60
    precompute_time = crontab(hour=h_pre, minute=m_pre)
    
    # Evaluation task runs every hour
    evaluation_time = crontab(minute=0)

    beat = {

        # ── Daily Pipeline ────────────────────────────────────────────────────
        "daily-pipeline-all-symbols": {
            "task":     "workers.pipeline_worker.run_pipeline_all",
            "schedule": pipeline_time,
            "kwargs":   {"timeframe": "today", "use_cache": False},
            "options":  {"queue": "pipeline"},
        },

        # ── Daily Training ────────────────────────────────────────────────────
        "daily-training-today": {
            "task":     "workers.training_worker.train_all_symbols",
            "schedule": training_time,
            "kwargs":   {"timeframe": "today"},
            "options":  {"queue": "training"},
        },

        # ── Daily Precompute ──────────────────────────────────────────────────
        "daily-precompute-today": {
            "task":     "workers.prediction_worker.precompute_predictions",
            "schedule": precompute_time,
            "kwargs":   {"timeframe": "today"},
            "options":  {"queue": "default"},
        },
        
        # ── Hourly Evaluation & Drift Detection ───────────────────────────────
        "hourly-evaluation": {
            "task":     "workers.evaluation_worker.run_prediction_evaluation",
            "schedule": evaluation_time,
            "options":  {"queue": "default"},
        },

        # ── Weekly Pipeline ───────────────────────────────────────────────────
        "weekly-pipeline": {
            "task":     "workers.pipeline_worker.run_pipeline_all",
            "schedule": crontab(
                hour         = int(h_pipe),
                minute       = int(m_pipe),
                day_of_week  = weekly_day,
            ),
            "kwargs":   {"timeframe": "weekly", "use_cache": False},
            "options":  {"queue": "pipeline"},
        },

        # ── Weekly Training ───────────────────────────────────────────────────
        "weekly-training": {
            "task":     "workers.training_worker.train_all_symbols",
            "schedule": crontab(
                hour        = int(h_train),
                minute      = int(m_train),
                day_of_week = weekly_day,
            ),
            "kwargs":   {"timeframe": "weekly"},
            "options":  {"queue": "training"},
        },

        # ── Weekly Precompute ─────────────────────────────────────────────────
        "weekly-precompute": {
            "task":     "workers.prediction_worker.precompute_predictions",
            "schedule": crontab(
                hour        = h_pre,
                minute      = m_pre,
                day_of_week = weekly_day,
            ),
            "kwargs":   {"timeframe": "weekly"},
            "options":  {"queue": "default"},
        },

        # ── Monthly Pipeline ──────────────────────────────────────────────────
        "monthly-pipeline": {
            "task":     "workers.pipeline_worker.run_pipeline_all",
            "schedule": crontab(
                hour         = int(h_pipe),
                minute       = int(m_pipe),
                day_of_month = monthly_day,
            ),
            "kwargs":   {"timeframe": "monthly", "use_cache": False},
            "options":  {"queue": "pipeline"},
        },

        # ── Monthly Training ──────────────────────────────────────────────────
        "monthly-training": {
            "task":     "workers.training_worker.train_all_symbols",
            "schedule": crontab(
                hour         = int(h_train),
                minute       = int(m_train),
                day_of_month = monthly_day,
            ),
            "kwargs":   {"timeframe": "monthly"},
            "options":  {"queue": "training"},
        },

        # ── Monthly Precompute ────────────────────────────────────────────────
        "monthly-precompute": {
            "task":     "workers.prediction_worker.precompute_predictions",
            "schedule": crontab(
                hour         = h_pre,
                minute       = m_pre,
                day_of_month = monthly_day,
            ),
            "kwargs":   {"timeframe": "monthly"},
            "options":  {"queue": "default"},
        },

        # ── Quarterly Pipeline ────────────────────────────────────────────────
        "quarterly-pipeline": {
            "task":     "workers.pipeline_worker.run_pipeline_all",
            "schedule": crontab(
                hour           = int(h_pipe),
                minute         = int(m_pipe),
                day_of_month   = monthly_day,
                month_of_year  = quarterly_months,
            ),
            "kwargs":   {"timeframe": "quarterly", "use_cache": False},
            "options":  {"queue": "pipeline"},
        },

        # ── Quarterly Training ────────────────────────────────────────────────
        "quarterly-training": {
            "task":     "workers.training_worker.train_all_symbols",
            "schedule": crontab(
                hour           = int(h_train),
                minute         = int(m_train),
                day_of_month   = monthly_day,
                month_of_year  = quarterly_months,
            ),
            "kwargs":   {"timeframe": "quarterly"},
            "options":  {"queue": "training"},
        },

        # ── Yearly Pipeline ───────────────────────────────────────────────────
        "yearly-pipeline": {
            "task":     "workers.pipeline_worker.run_pipeline_all",
            "schedule": crontab(
                hour           = int(h_pipe),
                minute         = int(m_pipe),
                day_of_month   = monthly_day,
                month_of_year  = "1",
            ),
            "kwargs":   {"timeframe": "yearly", "use_cache": False},
            "options":  {"queue": "pipeline"},
        },

        # ── Yearly Training ───────────────────────────────────────────────────
        "yearly-training": {
            "task":     "workers.training_worker.train_all_symbols",
            "schedule": crontab(
                hour           = int(h_train),
                minute         = int(m_train),
                day_of_month   = monthly_day,
                month_of_year  = "1",
            ),
            "kwargs":   {"timeframe": "yearly"},
            "options":  {"queue": "training"},
        },

        # ── Cache Flush ───────────────────────────────────────────────────────
        "daily-cache-flush": {
            "task":     "workers.pipeline_worker.refresh_cache",
            "schedule": cache_flush_time,
            "kwargs":   {},
            "options":  {"queue": "default"},
        },

        # ── Health Ping ───────────────────────────────────────────────────────
        "health-ping": {
            "task":     "workers.scheduler.ping",
            "schedule": crontab(minute="*/5"),
            "options":  {"queue": "default"},
        },
    }

    # ── Pre-market pipeline (optional — crypto has no pre-market) ─────────────
    if pre_market_time:
        beat["pre-market-pipeline"] = {
            "task":     "workers.pipeline_worker.run_pipeline_all",
            "schedule": _parse_crontab(pre_market_time),
            "kwargs":   {"timeframe": "today", "use_cache": True},
            "options":  {"queue": "pipeline"},
        }

    market_name = cfg.get("name", "Unknown Market")
    logger.info(f"Beat schedule built -> market={market_name} tasks={len(beat)}")
    return beat


# ─── Register Schedule ────────────────────────────────────────────────────────

celery_app.conf.beat_schedule      = _build_schedule()
celery_app.conf.beat_max_loop_interval = 5


# ─── Task Implementations ─────────────────────────────────────────────────────

@celery_app.task(
    name  = "workers.scheduler.ping",
    queue = "default",
)
def ping() -> dict:
    """Heartbeat — runs every 5 mins. Checks worker + DB + cache."""
    from datetime import datetime, timezone
    from app.dependencies.container import get_database, get_cache

    status = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "worker":    "ok",
        "database":  "unknown",
        "cache":     "unknown",
        "market":    get_active_market_name(),
    }

    try:
        get_database().ping()
        status["database"] = "ok"
    except Exception as e:
        status["database"] = f"error: {e}"
        logger.warning(f"DB ping failed: {e}")

    try:
        get_cache().ping()
        status["cache"] = "ok"
    except Exception as e:
        status["cache"] = f"error: {e}"
        logger.warning(f"Cache ping failed: {e}")

    logger.debug(f"Health ping -> {status}")
    return status


@celery_app.task(
    name  = "workers.scheduler.run_full_daily_cycle",
    queue = "pipeline",
)
def run_full_daily_cycle(symbol: str = None) -> dict:
    """
    Manually trigger full daily cycle:
    pipeline -> training -> cache flush.
    """
    from workers.pipeline_worker import run_pipeline, run_pipeline_all

    symbols = [symbol] if symbol else get_symbols()
    logger.info(f"Full daily cycle -> symbols={symbols}")

    task_ids = []
    for sym in symbols:
        task = run_pipeline.apply_async(
            args  = [sym, "today", False],
            queue = "pipeline",
        )
        task_ids.append({"symbol": sym, "task_id": task.id})

    return {
        "status":         "dispatched",
        "market":         get_active_market_name(),
        "symbols":        symbols,
        "pipeline_tasks": task_ids,
    }


def get_active_market_name() -> str:
    """Returns active market name for logging."""
    try:
        from app.core.config import get_active_market_name as _get
        return _get()
    except Exception:
        return "unknown"
