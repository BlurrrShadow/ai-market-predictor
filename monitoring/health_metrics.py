import os
import psutil
from datetime import datetime, timezone
from typing import Optional

from app.core.config import get_active_market_name, get_market_config
from app.core.constants import MODELS_DIR, TIMEFRAMES
from app.core.logger import get_logger

logger = get_logger(__name__)


class HealthMetrics:
    """
    Collects system + application health metrics.

    Covers:
      - System resources (CPU, RAM, disk)
      - Database connectivity + row counts
      - Cache stats
      - Model freshness (when were models last trained)
      - Worker status
      - Market context (active market, trading hours)
    """

    # ─── Public API ───────────────────────────────────────────────────────────

    def collect_all(self) -> dict:
        """
        Collect full health snapshot.
        Returns dict ready for /health/full endpoint or monitoring dashboard.
        """
        return {
            "timestamp":  datetime.now(timezone.utc).isoformat(),
            "market":     self.market_status(),
            "system":     self.system_resources(),
            "database":   self.database_health(),
            "cache":      self.cache_health(),
            "models":     self.model_freshness(),
            "workers":    self.worker_status(),
        }

    def market_status(self) -> dict:
        """Returns active market info + whether market is open right now."""
        try:
            cfg      = get_market_config()
            now_utc  = datetime.now(timezone.utc)
            hour_min = f"{now_utc.hour:02d}:{now_utc.minute:02d}"

            open_utc  = cfg.get("open_utc",  "03:45")
            close_utc = cfg.get("close_utc", "10:00")
            is_open   = open_utc <= hour_min <= close_utc

            # Skip weekends
            if now_utc.weekday() >= 5:    # 5=Saturday, 6=Sunday
                is_open = False

            return {
                "active_market": get_active_market_name(),
                "name":          cfg.get("name"),
                "timezone":      cfg.get("timezone"),
                "currency":      cfg.get("currency"),
                "open_utc":      open_utc,
                "close_utc":     close_utc,
                "is_open":       is_open,
                "current_utc":   hour_min,
            }
        except Exception as e:
            return {"error": str(e)}

    def system_resources(self) -> dict:
        """Returns CPU, RAM, disk usage."""
        try:
            cpu_pct  = psutil.cpu_percent(interval=1)
            ram      = psutil.virtual_memory()
            disk     = psutil.disk_usage("/")

            status = "ok"
            if cpu_pct > 90 or ram.percent > 90:
                status = "critical"
            elif cpu_pct > 75 or ram.percent > 75:
                status = "warning"

            return {
                "status":        status,
                "cpu_pct":       cpu_pct,
                "ram_total_gb":  round(ram.total / 1e9, 2),
                "ram_used_gb":   round(ram.used  / 1e9, 2),
                "ram_pct":       ram.percent,
                "disk_total_gb": round(disk.total / 1e9, 2),
                "disk_used_gb":  round(disk.used  / 1e9, 2),
                "disk_pct":      round(disk.percent, 2),
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def database_health(self) -> dict:
        """Check DB connectivity + row counts per table."""
        try:
            from app.dependencies.container import get_database
            db = get_database()
            db.ping()

            predictions = db.get_predictions(limit=1)
            metrics     = db.get_model_metrics(limit=1)

            return {
                "status":           "ok",
                "connected":        True,
                "prediction_count": self._count_table(db, "predictions"),
                "metrics_count":    self._count_table(db, "model_metrics"),
                "signal_count":     self._count_table(db, "signals"),
                "pipeline_runs":    self._count_table(db, "pipeline_runs"),
            }
        except Exception as e:
            logger.warning(f"DB health check failed: {e}")
            return {"status": "error", "connected": False, "error": str(e)}

    def cache_health(self) -> dict:
        """Check cache connectivity + memory stats."""
        try:
            from app.dependencies.container import get_cache
            cache = get_cache()
            cache.ping()
            stats = cache.get_stats()

            status = "ok"
            if stats.get("used_memory_mb", 0) > 400:
                status = "warning"

            return {
                "status":          status,
                "connected":       True,
                "key_count":       stats.get("key_count", 0),
                "used_memory_mb":  stats.get("used_memory_mb", 0),
                "peak_memory_mb":  stats.get("peak_memory_mb", 0),
            }
        except Exception as e:
            logger.warning(f"Cache health check failed: {e}")
            return {"status": "error", "connected": False, "error": str(e)}

    def model_freshness(self) -> dict:
        """
        Check when each model was last trained by inspecting
        file modification timestamps in models/saved/{timeframe}/
        """
        results = {}

        for timeframe in TIMEFRAMES:
            tf_dir = MODELS_DIR / timeframe
            if not tf_dir.exists():
                results[timeframe] = {"status": "missing", "files": []}
                continue

            files = list(tf_dir.iterdir())
            model_files = [
                f for f in files
                if f.suffix in (".joblib", ".pt") and f.is_file()
            ]

            if not model_files:
                results[timeframe] = {"status": "not_trained", "files": []}
                continue

            # Most recently modified model file
            latest     = max(model_files, key=lambda f: f.stat().st_mtime)
            mtime      = datetime.fromtimestamp(
                latest.stat().st_mtime,
                tz=timezone.utc,
            )
            age_hours  = (
                datetime.now(timezone.utc) - mtime
            ).total_seconds() / 3600

            # Flag as stale if older than expected refresh window
            stale_thresholds = {
                "today":     26,     # daily — stale after 26h
                "weekly":    170,    # weekly — stale after 170h (7 days + buffer)
                "monthly":   750,    # monthly
                "quarterly": 2200,   # quarterly
                "yearly":    8800,   # yearly
            }
            threshold  = stale_thresholds.get(timeframe, 48)
            is_stale   = age_hours > threshold

            results[timeframe] = {
                "status":       "stale" if is_stale else "ok",
                "last_trained": mtime.isoformat(),
                "age_hours":    round(age_hours, 2),
                "is_stale":     is_stale,
                "files":        [f.name for f in model_files],
            }

        return results

    def worker_status(self) -> dict:
        """Check Celery worker status via Redis."""
        try:
            from workers.pipeline_worker import celery_app
            inspect = celery_app.control.inspect(timeout=3)
            active  = inspect.active()
            stats   = inspect.stats()

            if active is None:
                return {
                    "status":        "no_workers",
                    "active_tasks":  0,
                    "worker_count":  0,
                }

            total_active = sum(len(tasks) for tasks in active.values())
            return {
                "status":        "ok",
                "worker_count":  len(active),
                "active_tasks":  total_active,
                "workers":       list(active.keys()),
            }

        except Exception as e:
            logger.warning(f"Worker status check failed: {e}")
            return {"status": "error", "error": str(e)}

    def check_and_alert(self) -> dict:
        """
        Collect metrics + send alerts if anything is critical.
        Called by scheduler health ping task.
        """
        from monitoring.alerts import alert_manager, AlertLevel

        metrics = self.collect_all()
        alerts_sent = []

        # ── System resource alerts ─────────────────────────────────────────
        sys = metrics.get("system", {})
        if sys.get("status") == "critical":
            alert_manager.system_alert(
                component = "System Resources",
                message   = (
                    f"CPU: {sys.get('cpu_pct')}% | "
                    f"RAM: {sys.get('ram_pct')}% | "
                    f"Disk: {sys.get('disk_pct')}%"
                ),
                level = AlertLevel.CRITICAL,
            )
            alerts_sent.append("system_critical")

        # ── Database alerts ───────────────────────────────────────────────
        if metrics.get("database", {}).get("status") == "error":
            alert_manager.system_alert(
                component = "Database",
                message   = f"Database unreachable: {metrics['database'].get('error')}",
                level     = AlertLevel.CRITICAL,
            )
            alerts_sent.append("db_down")

        # ── Stale model alerts ────────────────────────────────────────────
        for tf, model_info in metrics.get("models", {}).items():
            if model_info.get("is_stale"):
                alert_manager.send(
                    title   = f"⏰ Stale Model — {tf}",
                    message = (
                        f"Model for timeframe '{tf}' is {model_info['age_hours']:.0f}h old. "
                        f"Retrain recommended."
                    ),
                    level   = AlertLevel.WARNING,
                    context = model_info,
                )
                alerts_sent.append(f"stale_model_{tf}")

        # ── Worker alerts ─────────────────────────────────────────────────
        if metrics.get("workers", {}).get("status") == "no_workers":
            alert_manager.system_alert(
                component = "Celery Workers",
                message   = "No active Celery workers detected",
                level     = AlertLevel.CRITICAL,
            )
            alerts_sent.append("no_workers")

        metrics["alerts_sent"] = alerts_sent
        return metrics

    # ─── Private ──────────────────────────────────────────────────────────────

    def _count_table(self, db, table_name: str) -> int:
        """Returns row count for a DB table."""
        try:
            from sqlalchemy import text
            with db.get_session() as session:
                result = session.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
                return result.scalar() or 0
        except Exception:
            return -1
