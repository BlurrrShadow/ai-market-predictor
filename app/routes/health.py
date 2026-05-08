from fastapi import APIRouter
from datetime import datetime, timezone

from app.core.constants import API_VERSION
from app.core.logger import get_logger
from app.dependencies.container import get_cache, get_database

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health", tags=["Health"])
async def health_check():
    """Basic liveness check — is the API up?"""
    return {
        "status":    "ok",
        "version":   API_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/health/full", tags=["Health"])
async def full_health_check():
    """
    Deep health check — verifies DB and cache connectivity.
    Use this for readiness probes in Docker/K8s.
    """
    results = {
        "api":       {"status": "ok"},
        "database":  {"status": "unknown"},
        "cache":     {"status": "unknown"},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    # ── Check DB ──────────────────────────────────────────────────────────────
    try:
        db = get_database()
        db.ping()
        results["database"]["status"] = "ok"
    except Exception as e:
        logger.warning(f"DB health check failed: {e}")
        results["database"]["status"] = "error"
        results["database"]["detail"] = str(e)

    # ── Check Cache ───────────────────────────────────────────────────────────
    try:
        cache = get_cache()
        cache.ping()
        results["cache"]["status"] = "ok"
    except Exception as e:
        logger.warning(f"Cache health check failed: {e}")
        results["cache"]["status"] = "error"
        results["cache"]["detail"] = str(e)

    # ── Overall status ────────────────────────────────────────────────────────
    all_ok          = all(
        v["status"] == "ok"
        for v in results.values()
        if isinstance(v, dict) and "status" in v
    )
    results["overall"] = "ok" if all_ok else "degraded"

    return results
