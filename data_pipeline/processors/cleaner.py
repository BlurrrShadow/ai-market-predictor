import numpy as np
import pandas as pd

from app.core.config import get_processing_config
from app.core.logger import get_logger

logger = get_logger(__name__)


class DataCleaner:
    """
    Cleans raw OHLCV market data:
      - Removes duplicate rows
      - Drops invalid OHLCV values
      - Removes outliers via std threshold
      - Ensures correct dtypes
      - Sorts by date index
    """

    def __init__(self):
        cfg = get_processing_config()
        cleaner_cfg = cfg.get("cleaner", {})
        self.outlier_std   = cfg.get("outlier_std_threshold", cleaner_cfg.get("outlier_std", 3.5))
        self.min_rows      = cfg.get("min_rows_required", cleaner_cfg.get("min_rows", 50))

    # ─── Public API ───────────────────────────────────────────────────────────

    def clean(self, df: pd.DataFrame, symbol: str = "") -> pd.DataFrame:
        """
        Full cleaning pipeline. Returns cleaned DataFrame.
        Raises ValueError if DataFrame has too few rows after cleaning.
        """
        logger.info(f"Cleaning data -> symbol={symbol} input_rows={len(df)}")

        df = self._ensure_index(df)
        df = self._drop_duplicates(df)
        df = self._enforce_dtypes(df)
        df = self._drop_invalid_ohlcv(df)
        df = self._remove_outliers(df)
        df = self._sort_index(df)

        if len(df) < self.min_rows:
            raise ValueError(
                f"Too few rows after cleaning for {symbol}: "
                f"{len(df)} < {self.min_rows}"
            )

        logger.info(f"Cleaning complete -> symbol={symbol} output_rows={len(df)}")
        return df

    # ─── Private Steps ────────────────────────────────────────────────────────

    def _ensure_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure index is DatetimeIndex named 'date'."""
        if not isinstance(df.index, pd.DatetimeIndex):
            if "date" in df.columns:
                df = df.set_index("date")
            df.index = pd.to_datetime(df.index)
        df.index.name = "date"
        return df

    def _drop_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        before = len(df)
        df = df[~df.index.duplicated(keep="last")]
        dropped = before - len(df)
        if dropped:
            logger.debug(f"Dropped {dropped} duplicate rows")
        return df

    def _enforce_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cast OHLCV columns to float64."""
        numeric_cols = ["open", "high", "low", "close", "volume"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def _drop_invalid_ohlcv(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop rows where:
          - close <= 0
          - high < low
          - open or close is NaN
          - volume < 0
        """
        before = len(df)
        required = ["open", "high", "low", "close"]
        df = df.dropna(subset=[c for c in required if c in df.columns])

        if "close" in df.columns:
            df = df[df["close"] > 0]

        if "high" in df.columns and "low" in df.columns:
            df = df[df["high"] >= df["low"]]

        if "volume" in df.columns:
            df = df[df["volume"] >= 0]

        dropped = before - len(df)
        if dropped:
            logger.debug(f"Dropped {dropped} invalid OHLCV rows")
        return df

    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove rows where close price deviates beyond N std from rolling mean.
        Uses a 30-day rolling window to catch local anomalies.
        """
        if "close" not in df.columns:
            return df

        before    = len(df)
        roll_mean = df["close"].rolling(window=30, min_periods=5).mean()
        roll_std  = df["close"].rolling(window=30, min_periods=5).std()

        lower = roll_mean - self.outlier_std * roll_std
        upper = roll_mean + self.outlier_std * roll_std

        mask  = (df["close"] >= lower) & (df["close"] <= upper)
        df    = df[mask | roll_std.isna()]        # keep rows before window fills

        dropped = before - len(df)
        if dropped:
            logger.debug(f"Removed {dropped} outlier rows (std_threshold={self.outlier_std})")
        return df

    def _sort_index(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_index()
