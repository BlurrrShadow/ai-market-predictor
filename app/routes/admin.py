from fastapi import APIRouter, HTTPException, Header
from typing import Optional
from datetime import datetime, timezone

from app.core.config import EnvConfig
from app.core.logger import get_logger
from app.dependencies.container import get_cache, get_database

logger = get_logger(__name__)
router = APIRouter()


def _verify_admin(x_admin_key: Optional[str]):
    """Simple header-based admin auth. Replace with JWT in production."""
    if x_admin_key != EnvConfig.SECRET_KEY:
        raise HTTPException(status_code=403, detail="Invalid admin key")


# ─── Cache Controls ───────────────────────────────────────────────────────────

@router.post("/admin/cache/flush", tags=["Admin"])
async def flush_cache(x_admin_key: Optional[str] = Header(None)):
    """Flush all cached predictions."""
    _verify_admin(x_admin_key)
    try:
        cache = get_cache()
        cache.flush_all()
        logger.info("Cache flushed by admin")
        return {"status": "ok", "message": "Cache flushed"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/admin/cache/{symbol}", tags=["Admin"])
async def flush_symbol_cache(
    symbol:       str,
    x_admin_key:  Optional[str] = Header(None),
):
    """Flush cached predictions for a specific symbol."""
    _verify_admin(x_admin_key)
    try:
        cache   = get_cache()
        deleted = cache.flush_pattern(f"*{symbol.upper()}*")
        logger.info(f"Cache flushed for symbol: {symbol}")
        return {
            "status":       "ok",
            "symbol":       symbol.upper(),
            "keys_deleted": deleted,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Model Controls ───────────────────────────────────────────────────────────

@router.get("/admin/models", tags=["Admin"])
async def list_saved_models(x_admin_key: Optional[str] = Header(None)):
    """List all saved model files grouped by timeframe."""
    _verify_admin(x_admin_key)

    from app.core.constants import MODELS_DIR, TIMEFRAMES

    model_map = {}
    for tf in TIMEFRAMES:
        tf_dir = MODELS_DIR / tf
        if tf_dir.exists():
            model_map[tf] = [f.name for f in tf_dir.iterdir() if f.is_file()]
        else:
            model_map[tf] = []

    return {
        "models":    model_map,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.post("/admin/models/reload", tags=["Admin"])
async def reload_models(x_admin_key: Optional[str] = Header(None)):
    """
    Clear in-memory model cache so next request reloads
    from disk. Useful after retraining without restart.
    """
    _verify_admin(x_admin_key)
    try:
        from app.dependencies.container import get_prediction_service
        svc = get_prediction_service()
        svc.model_loader.invalidate()
        logger.info("Model cache reloaded by admin")
        return {"status": "ok", "message": "Model cache cleared — will reload on next request"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/admin/train/{timeframe}", tags=["Admin"])
async def trigger_training(
    timeframe:   str,
    symbol:      str = "AAPL",
    x_admin_key: Optional[str] = Header(None),
):
    """Manually trigger model training for a timeframe (runs in background)."""
    _verify_admin(x_admin_key)

    from app.core.constants import TIMEFRAMES
    if timeframe not in TIMEFRAMES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid timeframe. Must be one of {TIMEFRAMES}"
        )

    try:
        import subprocess, sys
        subprocess.Popen(
            [
                sys.executable, "scripts/train_model.py",
                "--symbol",    symbol,
                "--timeframe", timeframe,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        logger.info(f"Training triggered -> symbol={symbol} timeframe={timeframe}")
        return {
            "status":    "triggered",
            "symbol":    symbol,
            "timeframe": timeframe,
            "message":   f"Training started in background for {symbol}/{timeframe}",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Cache Stats ──────────────────────────────────────────────────────────────

@router.get("/admin/cache/stats", tags=["Admin"])
async def cache_stats(x_admin_key: Optional[str] = Header(None)):
    """Returns Redis memory usage + key count."""
    _verify_admin(x_admin_key)
    try:
        cache = get_cache()
        return cache.get_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/admin/cache/keys", tags=["Admin"])
async def cache_keys(x_admin_key: Optional[str] = Header(None)):
    """Returns all active cache keys."""
    _verify_admin(x_admin_key)
    try:
        cache = get_cache()
        keys  = cache.get_all_keys()
        return {
            "count": len(keys),
            "keys":  keys,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── DB Stats ─────────────────────────────────────────────────────────────────

@router.get("/admin/db/predictions", tags=["Admin"])
async def recent_predictions(
    symbol:      Optional[str] = None,
    timeframe:   Optional[str] = None,
    limit:       int           = 20,
    x_admin_key: Optional[str] = Header(None),
):
    """Fetch recent predictions from DB."""
    _verify_admin(x_admin_key)
    try:
        db      = get_database()
        records = db.get_predictions(
            symbol    = symbol,
            timeframe = timeframe,
            limit     = limit,
        )
        return {
            "count":   len(records),
            "results": records,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/admin/db/metrics", tags=["Admin"])
async def model_metrics(
    model_name:  Optional[str] = None,
    timeframe:   Optional[str] = None,
    limit:       int           = 20,
    x_admin_key: Optional[str] = Header(None),
):
    """Fetch model training metrics from DB."""
    _verify_admin(x_admin_key)
    try:
        db      = get_database()
        records = db.get_model_metrics(
            model_name = model_name,
            timeframe  = timeframe,
            limit      = limit,
        )
        return {
            "count":   len(records),
            "results": records,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── System Info ──────────────────────────────────────────────────────────────

@router.get("/admin/info", tags=["Admin"])
async def system_info(x_admin_key: Optional[str] = Header(None)):
    """Returns runtime environment info."""
    _verify_admin(x_admin_key)

    import platform, sys
    return {
        "python":      sys.version,
        "platform":    platform.platform(),
        "environment": EnvConfig.ENVIRONMENT,
        "timestamp":   datetime.now(timezone.utc).isoformat(),
    }
