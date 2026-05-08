import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

from app.core.constants import FEATURES_DATA_DIR
from app.core.logger import get_logger

logger = get_logger(__name__)

SCALER_DIR = FEATURES_DATA_DIR / "scalers"


class DataNormalizer:
    """
    Scales feature columns for model training and inference.

    Supports:
      - minmax    -> [0, 1] range         (good for LSTM/Transformer)
      - standard  -> zero mean, unit std  (good for XGBoost)
      - robust    -> median-based         (outlier resistant)

    Scalers are saved per symbol so inference uses the same scale as training.
    """

    SCALERS = {
        "minmax":   MinMaxScaler,
        "standard": StandardScaler,
        "robust":   RobustScaler,
    }

    def __init__(self, method: str = "minmax"):
        if method not in self.SCALERS:
            raise ValueError(f"method must be one of {list(self.SCALERS.keys())}")
        self.method  = method
        self.scaler  = None
        SCALER_DIR.mkdir(parents=True, exist_ok=True)

    # ─── Public API ───────────────────────────────────────────────────────────

    def fit_transform(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str = "today",
        exclude_cols: list = None,
    ) -> pd.DataFrame:
        """
        Fit scaler on df and transform. Saves scaler to disk.
        """
        exclude_cols = exclude_cols or ["symbol", "target"]
        feature_cols = [c for c in df.columns if c not in exclude_cols]

        logger.info(
            f"Fitting normalizer -> symbol={symbol} timeframe={timeframe} "
            f"method={self.method} cols={len(feature_cols)}"
        )

        self.scaler = self.SCALERS[self.method]()
        df_scaled   = df.copy()

        # Handle infinity and NaN
        for col in feature_cols:
            df_scaled[col] = df_scaled[col].replace([np.inf, -np.inf], np.nan)
            df_scaled[col] = df_scaled[col].fillna(0)

        df_scaled[feature_cols] = self.scaler.fit_transform(df_scaled[feature_cols])
        self._save_scaler(symbol, timeframe)

        return df_scaled

    def transform(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str = "today",
        exclude_cols: list = None,
    ) -> pd.DataFrame:
        """
        Transform df using a previously saved scaler.
        """
        exclude_cols = exclude_cols or ["symbol", "target"]
        logger.info(f"Transforming features -> symbol={symbol} timeframe={timeframe}")
        
        if self.scaler is None:
            self._load_scaler(symbol, timeframe)

        scaler_features = list(self.scaler.feature_names_in_)
        df_scaled = df.copy()
        
        # Handle infinity and NaN for all columns passed to scaler
        for col in scaler_features:
            if col not in df_scaled.columns:
                 raise ValueError(f"Missing column for normalization: {col}")
            df_scaled[col] = df_scaled[col].replace([np.inf, -np.inf], np.nan)
            df_scaled[col] = df_scaled[col].fillna(0)

        df_scaled[scaler_features] = self.scaler.transform(df_scaled[scaler_features])
        return df_scaled[scaler_features]

    def inverse_transform(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str = "today",
        exclude_cols: list = None,
    ) -> pd.DataFrame:
        """Reverse scaling — useful for interpreting outputs."""
        exclude_cols = exclude_cols or ["symbol", "target"]
        
        if self.scaler is None:
            self._load_scaler(symbol, timeframe)

        scaler_features = list(self.scaler.feature_names_in_)
        df_inv = df.copy()
        df_inv[scaler_features] = self.scaler.inverse_transform(df[scaler_features])
        return df_inv

    # ─── Scaler Persistence ───────────────────────────────────────────────────

    def _save_scaler(self, symbol: str, timeframe: str):
        path = SCALER_DIR / f"{symbol}_{timeframe}_{self.method}_scaler.joblib"
        joblib.dump(self.scaler, path)
        logger.debug(f"Saved scaler -> {path}")

    def _load_scaler(self, symbol: str, timeframe: str):
        path = SCALER_DIR / f"{symbol}_{timeframe}_{self.method}_scaler.joblib"
        if not path.exists():
            # Fallback to old name for compatibility during transition
            old_path = SCALER_DIR / f"{symbol}_{self.method}_scaler.joblib"
            if old_path.exists():
                path = old_path
            else:
                raise FileNotFoundError(f"No scaler found for {symbol}/{timeframe}")
        
        self.scaler = joblib.load(path)
        logger.debug(f"Loaded scaler -> {path}")
