from pathlib import Path

# ─── Root Paths ───────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parents[2]  # ai-market-predictor/

CONFIG_DIR = ROOT_DIR / "configs"
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models" / "saved"
MODELS_V2_DIR = MODELS_DIR / "v2"
LOGS_DIR = ROOT_DIR / "logs"

# ─── Data Subdirs ─────────────────────────────────────────────────────────────
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DATA_DIR = DATA_DIR / "features"
DATASETS_DATA_DIR = DATA_DIR / "datasets"

# ─── Config File Paths ────────────────────────────────────────────────────────
MODEL_CONFIG_PATH = CONFIG_DIR / "model_config.yaml"
PIPELINE_CONFIG_PATH = CONFIG_DIR / "pipeline_config.yaml"
API_CONFIG_PATH = CONFIG_DIR / "api_config.yaml"

# ─── Timeframes ───────────────────────────────────────────────────────────────
TIMEFRAMES = ["today", "weekly", "monthly", "quarterly", "yearly"]

TIMEFRAME_LABEL_MAP = {
    "today":     "Intraday / Next Day",
    "weekly":    "Next 7 Days",
    "monthly":   "Next 30 Days",
    "quarterly": "Next 90 Days",
    "yearly":    "Next 365 Days",
}

# ─── Intraday Horizons ────────────────────────────────────────────────────────
# Supported intraday prediction horizons in minutes
INTRADAY_HORIZONS = [10, 30, 60, 120, 180, 240]

# All intraday horizons map to the "today" model for inference
INTRADAY_MODEL_TIMEFRAME = "today"

# ─── Precomputed vs Live Routing ──────────────────────────────────────────────
# These timeframes are precomputed after market close and stored in DB
PRECOMPUTED_TIMEFRAMES = ["today", "weekly", "monthly", "quarterly", "yearly"]

# Cache TTLs (seconds)
CACHE_TTL_INTRADAY     = 120    # 2 minutes — short-lived for live inference
CACHE_TTL_PRECOMPUTED  = 3600   # 1 hour — long-lived for stored predictions


# ─── Model Names ──────────────────────────────────────────────────────────────
MODEL_XGBOOST     = "xgboost"
MODEL_LSTM        = "lstm"
MODEL_TRANSFORMER = "transformer"
MODEL_ENSEMBLE    = "ensemble"

SUPPORTED_MODELS = [MODEL_XGBOOST, MODEL_LSTM, MODEL_TRANSFORMER, MODEL_ENSEMBLE]

# ─── Signal Labels ────────────────────────────────────────────────────────────
SIGNAL_UP   = "UP"
SIGNAL_DOWN = "DOWN"
SIGNAL_HOLD = "HOLD"

# ─── Sector Classification ────────────────────────────────────────────────────
# Maps symbol -> sector ID for context-aware global model training.
# Sector IDs are stable integers so the model can learn sector patterns.
SECTOR_MAP = {
    # ── India (NSE) ────────────────────────────────────────────────────────────
    "RELIANCE.NS":   1,   # Energy / Conglomerate
    "TCS.NS":        2,   # IT
    "HDFCBANK.NS":   3,   # Banking
    "INFY.NS":       2,   # IT
    "ICICIBANK.NS":  3,   # Banking
    "SBIN.NS":       3,   # Banking
    "BAJFINANCE.NS": 4,   # Finance / NBFC
    "HINDUNILVR.NS": 5,   # FMCG
    "WIPRO.NS":      2,   # IT
    "ADANIENT.NS":   6,   # Infrastructure / Conglomerate
    "TATAMOTORS.NS": 7,   # Automobile
    "MARUTI.NS":     7,   # Automobile
    "^NSEI":         0,   # Index
    "^BSESN":        0,   # Index
    # ── US ─────────────────────────────────────────────────────────────────────
    "AAPL":  8,   # Tech (Hardware)
    "TSLA":  7,   # Automobile / EV
    "MSFT":  2,   # Tech (Software)
    "GOOGL": 9,   # Tech (Advertising)
    "AMZN":  10,  # E-commerce / Cloud
    "NVDA":  11,  # Semiconductors
    "META":  9,   # Tech (Social / Advertising)
    "NFLX":  12,  # Entertainment / Streaming
    "SPY":   0,   # Index
    "QQQ":   0,   # Index
    # ── Crypto ─────────────────────────────────────────────────────────────────
    "BTC-USD":  13,  # Crypto L1
    "ETH-USD":  13,  # Crypto L1
    "BNB-USD":  14,  # Crypto Exchange
    "SOL-USD":  13,  # Crypto L1
    "XRP-USD":  15,  # Crypto Payments
    "ADA-USD":  13,  # Crypto L1
    "DOGE-USD": 16,  # Crypto Meme
    "AVAX-USD": 13,  # Crypto L1
}

SECTOR_LABELS = {
    0:  "Index",
    1:  "Energy / Conglomerate",
    2:  "IT / Software",
    3:  "Banking",
    4:  "Finance / NBFC",
    5:  "FMCG",
    6:  "Infrastructure",
    7:  "Automobile",
    8:  "Tech Hardware",
    9:  "Tech Advertising",
    10: "E-commerce / Cloud",
    11: "Semiconductors",
    12: "Entertainment",
    13: "Crypto L1",
    14: "Crypto Exchange",
    15: "Crypto Payments",
    16: "Crypto Meme",
}

DEFAULT_SECTOR_ID = 99  # Unknown symbols get this sector


def get_symbol_id(symbol: str) -> int:
    """Deterministic integer ID for a symbol. Uses hash for unknown symbols."""
    # Known symbols get a stable low integer
    known = list(SECTOR_MAP.keys())
    symbol_upper = symbol.upper()
    if symbol_upper in known:
        return known.index(symbol_upper) + 1
    # Unknown symbols: deterministic hash to an integer
    return abs(hash(symbol_upper)) % 10000 + 1000


def get_sector_id(symbol: str) -> int:
    """Returns sector ID for a symbol. Falls back to DEFAULT_SECTOR_ID."""
    return SECTOR_MAP.get(symbol.upper(), DEFAULT_SECTOR_ID)


# ─── Prediction Output Keys ───────────────────────────────────────────────────
KEY_SYMBOL      = "symbol"
KEY_TIMEFRAME   = "timeframe"
KEY_SIGNAL      = "signal"
KEY_CONFIDENCE  = "confidence"
KEY_PROBABILITY = "probability"
KEY_MODEL_USED  = "model_used"
KEY_TIMESTAMP   = "timestamp"

# ─── Feature Engineering ──────────────────────────────────────────────────────
RSI_PERIOD         = 14
MACD_FAST          = 12
MACD_SLOW          = 26
MACD_SIGNAL        = 9
BOLLINGER_PERIOD   = 20
BOLLINGER_STD      = 2
EMA_SHORT          = 20
EMA_LONG           = 50
ATR_PERIOD         = 14
OBV_ENABLED        = True

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_FILE       = LOGS_DIR / "app.log"
LOG_LEVEL      = "INFO"
LOG_MAX_BYTES  = 10 * 1024 * 1024   # 10 MB
LOG_BACKUP_COUNT = 5

# ─── Cache ────────────────────────────────────────────────────────────────────
CACHE_PREFIX         = "market_predictor:"
CACHE_PREDICTION_TTL = 300   # seconds
CACHE_FEATURE_TTL    = 3600  # seconds

# ─── Database ─────────────────────────────────────────────────────────────────
DB_PREDICTIONS_TABLE = "predictions"
DB_SIGNALS_TABLE     = "signals"
DB_METRICS_TABLE     = "model_metrics"

# ─── API ──────────────────────────────────────────────────────────────────────
API_VERSION    = "v1"
API_PREFIX     = f"/api/{API_VERSION}"
HEALTH_ROUTE   = "/health"
PREDICT_ROUTE  = f"{API_PREFIX}/predict"
ADMIN_ROUTE    = f"{API_PREFIX}/admin"

# ─── Output Directories ───────────────────────────────────────────────────────
OUTPUTS_DIR          = ROOT_DIR / "outputs"
OUTPUTS_MODELS_DIR   = OUTPUTS_DIR / "models"
OUTPUTS_BACKTEST_DIR = OUTPUTS_DIR / "backtests"
OUTPUTS_REPORTS_DIR  = OUTPUTS_DIR / "reports"


# ─── Model File Extensions ────────────────────────────────────────────────────
MODEL_FILE_EXTENSION_JOBLIB = ".joblib"   # XGBoost, RF, LightGBM
MODEL_FILE_EXTENSION_TORCH  = ".pt"       # LSTM, Transformer
MODEL_METADATA_FILE         = "metadata.json"


# ─── Data Pipeline ────────────────────────────────────────────────────────────
PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]

SUPPORTED_INTERVALS = {
    "today":     "1d",
    "weekly":    "1d",
    "monthly":   "1d",
    "quarterly": "1d",
    "yearly":    "1d",
}

DEFAULT_FETCH_PERIOD = {
    "today":     "10y",
    "weekly":    "10y",
    "monthly":   "10y",
    "quarterly": "5y",
    "yearly":    "10y",
}


# ─── Feature Engineering (extended) ──────────────────────────────────────────
STOCH_K_PERIOD     = 14
STOCH_D_PERIOD     = 3
WILLIAMS_R_PERIOD  = 14
CCI_PERIOD         = 20
LAG_PERIODS        = [1, 2, 3, 5, 10, 21]   # lag feature windows


# ─── Model Training ───────────────────────────────────────────────────────────
TRAIN_TEST_SPLIT_RATIO = 0.8     # 80% train, 20% test
CV_FOLDS               = 5
MIN_TRAIN_SAMPLES      = 252     # minimum 1 year of daily data


# ─── Backtesting Defaults ─────────────────────────────────────────────────────
DEFAULT_INITIAL_CAPITAL  = 100_000.0   # INR
DEFAULT_TRANSACTION_COST = 0.001       # 0.1%
DEFAULT_SLIPPAGE         = 0.0005      # 0.05%
DEFAULT_MIN_CONFIDENCE   = 0.55        # 55% confidence threshold


# ─── API Routes (extended) ────────────────────────────────────────────────────
BACKTEST_ROUTE           = f"{API_PREFIX}/backtest"
SYMBOLS_ROUTE            = f"{API_PREFIX}/symbols"
METRICS_ROUTE            = f"{API_PREFIX}/metrics"
RETRAIN_ROUTE            = f"{API_PREFIX}/admin/retrain"
REQUEST_TIMEOUT_SECONDS  = 30
MAX_SYMBOLS_PER_REQUEST  = 50


# ─── Scheduler ────────────────────────────────────────────────────────────────
SCHEDULER_TIMEZONE = "Asia/Kolkata"   # overridden by market_config at runtime
