import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).resolve().parents[2]
CONFIGS_DIR = ROOT_DIR / "configs"


# ─── YAML Loader ──────────────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def _load_yaml(filename: str) -> dict:
    path = CONFIGS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f) or {}


# ─── Environment Config ───────────────────────────────────────────────────────

class EnvConfig:
    ENVIRONMENT:  str = os.getenv("ENVIRONMENT",  "development")
    DATABASE_URL: str = os.getenv("DATABASE_URL",  "sqlite:///./market_predictor.db")
    REDIS_URL:    str = os.getenv("REDIS_URL",     "redis://localhost:6379/0")
    SECRET_KEY:   str = os.getenv("SECRET_KEY",    "dev-secret-key")
    LOG_LEVEL:    str = os.getenv("LOG_LEVEL",     "INFO")
    CACHE_ENABLED: bool = os.getenv("CACHE_ENABLED", "true").lower() == "true"
    NEWS_API_KEY: str = os.getenv("NEWS_API_KEY", "")
    ALPHA_VANTAGE_KEY: str = os.getenv("ALPHA_VANTAGE_KEY", "")


# ─── Config Accessors ─────────────────────────────────────────────────────────

def get_api_config() -> dict:
    return _load_yaml("api_config.yaml")

def get_fetch_config() -> dict:
    return _load_yaml("pipeline_config.yaml").get("fetch", {})

def get_pipeline_config() -> dict:
    return _load_yaml("pipeline_config.yaml")

def get_server_config() -> dict:
    return get_api_config().get("server", {})


# ─── Market Config ────────────────────────────────────────────────────────────

def get_market_config() -> dict:
    """Returns active market config block."""
    cfg           = _load_yaml("market_config.yaml")
    active_market = cfg.get("active_market", "india")
    markets       = cfg.get("markets", {})

    if active_market not in markets:
        raise ValueError(
            f"Unknown market: '{active_market}'. "
            f"Available: {list(markets.keys())}"
        )

    return markets[active_market]


def get_active_market_name() -> str:
    """Returns active market key e.g. 'india', 'us', 'crypto'."""
    return _load_yaml("market_config.yaml").get("active_market", "india")


def get_symbols() -> list[str]:
    """Returns symbol list for active market."""
    return get_market_config().get("symbols", [])


def get_market_schedule() -> dict:
    """Returns pipeline/training/cache schedule times for active market."""
    return get_market_config().get("schedule", {})


def get_market_timezone() -> str:
    """Returns timezone string for active market e.g. 'Asia/Kolkata'."""
    return get_market_config().get("timezone", "UTC")


def get_market_currency() -> str:
    """Returns currency code for active market e.g. 'INR', 'USD'."""
    return get_market_config().get("currency", "USD")


# ─── Model Config ─────────────────────────────────────────────────────────────

def get_model_config() -> dict:
    return _load_yaml("model_config.yaml")

def get_model_for_timeframe(timeframe: str) -> str:
    """Returns model name assigned to given timeframe."""
    mapping = get_model_config().get("timeframe_model_map", {})
    model   = mapping.get(timeframe)
    if not model:
        raise ValueError(
            f"No model mapped for timeframe: '{timeframe}'. "
            f"Check configs/model_config.yaml -> timeframe_model_map"
        )
    return model

def get_model_params(model_name: str) -> dict:
    """Returns hyperparameters for a given model."""
    return get_model_config().get("models", {}).get(model_name, {})


# ─── Cache Config ─────────────────────────────────────────────────────────────

def get_cache_config() -> dict:
    return get_api_config().get("cache", {})

def get_cache_ttl(key: str = "prediction") -> int:
    return get_cache_config().get("ttl", {}).get(key, 300)

# ─── Directory Helpers ────────────────────────────────────────────────────────

def get_data_dir() -> Path:
    """Returns path to datasets directory for active market."""
    market = get_active_market_name()
    path   = ROOT_DIR / "data" / market
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_dir() -> Path:
    """Returns path to saved models directory for active market."""
    market = get_active_market_name()
    path   = ROOT_DIR / "models" / "saved" / market
    path.mkdir(parents=True, exist_ok=True)
    return path


# ─── Timeframes ───────────────────────────────────────────────────────────────

def get_timeframes() -> list[str]:
    """Returns all supported timeframes from model config."""
    mapping = get_model_config().get("timeframe_model_map", {})
    return list(mapping.keys())


# ─── Extended Config Accessors ────────────────────────────────────────────────

def get_training_config() -> dict:
    """Returns training hyperparameter defaults from model_config.yaml."""
    return get_model_config().get("training", {})


def get_feature_config() -> dict:
    """Returns feature engineering config from pipeline_config.yaml."""
    return _load_yaml("pipeline_config.yaml").get("features", {})


def get_backtest_config() -> dict:
    """Returns backtesting defaults from pipeline_config.yaml."""
    return _load_yaml("pipeline_config.yaml").get("backtest", {})


def get_logging_config() -> dict:
    """Returns logging config from api_config.yaml."""
    return get_api_config().get("logging", {})


# ─── Market Hours ─────────────────────────────────────────────────────────────

def is_market_open() -> bool:
    """Returns True if current time is within active market trading hours."""
    from datetime import datetime
    import pytz

    schedule = get_market_schedule()
    tz_str   = get_market_timezone()

    open_time  = schedule.get("market_open",  "09:15")
    close_time = schedule.get("market_close", "15:30")

    tz  = pytz.timezone(tz_str)
    now = datetime.now(tz)

    # Skip weekends
    if now.weekday() >= 5:
        return False

    open_dt  = now.replace(
        hour=int(open_time.split(":")[0]),
        minute=int(open_time.split(":")[1]),
        second=0, microsecond=0
    )
    close_dt = now.replace(
        hour=int(close_time.split(":")[0]),
        minute=int(close_time.split(":")[1]),
        second=0, microsecond=0
    )

    return open_dt <= now <= close_dt

# ─── Aliases ──────────────────────────────────────────────────────────────────
get_data_dirs = get_data_dir   # alias for backward compatibility

# ─── Processing Config ────────────────────────────────────────────────────────

def get_processing_config() -> dict:
    """Returns data processing/cleaning config from pipeline_config.yaml."""
    return _load_yaml("pipeline_config.yaml").get("processing", {})


# ─── Features Config Alias ────────────────────────────────────────────────────
get_features_config = get_feature_config  # alias for trend_features.py
