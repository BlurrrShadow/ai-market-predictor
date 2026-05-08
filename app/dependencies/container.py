from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from app.core.config import (
    EnvConfig,
    get_api_config,
    get_model_config,
    get_pipeline_config,
    get_model_for_timeframe,
    get_model_params,
    get_cache_config,
)
from app.core.logger import get_logger
from storage.database import Database
from storage.cache import Cache

logger = get_logger(__name__)


# ─── Database ─────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_database() -> Database:
    """Singleton database connection."""
    logger.info("Initializing database connection...")
    db = Database(url=EnvConfig.DATABASE_URL)
    db.connect()
    return db


async def get_db() -> Database:
    """FastAPI dependency — injects DB into routes."""
    return get_database()


# ─── Cache ────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_cache() -> Cache:
    """Singleton Redis cache connection."""
    logger.info("Initializing cache connection...")
    cache_cfg = get_cache_config()
    return Cache(
        url=EnvConfig.REDIS_URL,
        enabled=cache_cfg.get("enabled", True),
        default_ttl=cache_cfg.get("ttl_seconds", 300),
    )


async def get_cache_dep() -> Cache:
    """FastAPI dependency — injects Cache into routes."""
    return get_cache()


# ─── Config Dependencies ──────────────────────────────────────────────────────

async def get_model_cfg() -> dict:
    """FastAPI dependency — injects model config."""
    return get_model_config()


async def get_pipeline_cfg() -> dict:
    """FastAPI dependency — injects pipeline config."""
    return get_pipeline_config()


async def get_api_cfg() -> dict:
    """FastAPI dependency — injects API config."""
    return get_api_config()


# ─── Service Dependencies ─────────────────────────────────────────────────────

def get_prediction_service():
    """
    FastAPI dependency — injects PredictionService.
    Import is inline to avoid circular imports.
    """
    from app.services.prediction_service import PredictionService
    from app.services.model_loader import ModelLoader
    from app.services.signal_service import SignalService

    model_loader = ModelLoader()
    signal_service = SignalService()
    return PredictionService(
        model_loader=model_loader,
        signal_service=signal_service,
        cache=get_cache(),
        db=get_database(),
    )


# ─── Type Aliases (use in route function signatures) ──────────────────────────

DBDep       = Annotated[Database,   Depends(get_db)]
CacheDep    = Annotated[Cache,      Depends(get_cache_dep)]
ModelCfgDep = Annotated[dict,       Depends(get_model_cfg)]
PredSvcDep  = Annotated[object,     Depends(get_prediction_service)]
