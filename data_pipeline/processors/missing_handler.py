import numpy as np
import pandas as pd

from app.core.config import get_processing_config
from app.core.logger import get_logger

logger = get_logger(__name__)


class MissingValueHandler:
    """
    Handles missing values in market data.

    Strategies:
      - forward   -> forward fill (carry last known value)
      - backward  -> backward fill
      - interpolate -> linear interpolation
      - drop      -> drop rows with any NaN

    Forward fill is the default and most appropriate for time-series
    market data — a missing day just carries the last known price.
    """

    STRATEGIES = ["forward", "backward", "interpolate", "drop"]

    def __init__(self):
        cfg = get_processing_config()
        self.strategy = cfg.get("fill_method", "forward")

        if self.strategy not in self.STRATEGIES:
            raise ValueError(
                f"fill_method must be one of {self.STRATEGIES}"
            )

    # ─── Public API ───────────────────────────────────────────────────────────

    def handle(self, df: pd.DataFrame, symbol: str = "") -> pd.DataFrame:
        """
        Handle missing values in df using configured strategy.
        Logs before/after missing counts.
        """
        before = df.isnull().sum().sum()

        if before == 0:
            logger.debug(f"No missing values found for {symbol}")
            return df

        logger.info(
            f"Handling missing values -> symbol={symbol} "
            f"strategy={self.strategy} missing_cells={before}"
        )

        df = self._apply_strategy(df)
        df = self._fill_remaining(df)     # catch anything strategy missed

        after = df.isnull().sum().sum()
        logger.info(
            f"Missing value handling complete -> "
            f"before={before} after={after}"
        )
        return df

    def report(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns a summary DataFrame of missing values per column.
        Useful for debugging pipeline issues.
        """
        missing = df.isnull().sum()
        pct     = (missing / len(df) * 100).round(2)
        report  = pd.DataFrame({
            "missing_count":   missing,
            "missing_percent": pct,
        })
        return report[report["missing_count"] > 0].sort_values(
            "missing_count", ascending=False
        )

    # ─── Private ──────────────────────────────────────────────────────────────

    def _apply_strategy(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.strategy == "forward":
            return df.ffill()

        elif self.strategy == "backward":
            return df.bfill()

        elif self.strategy == "interpolate":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].interpolate(
                method="time",
                limit_direction="forward",
            )
            return df

        elif self.strategy == "drop":
            before = len(df)
            df = df.dropna()
            logger.debug(f"Dropped {before - len(df)} rows with NaN")
            return df

        return df

    def _fill_remaining(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        After main strategy, catch any remaining NaNs:
          - numeric cols -> fill with column median
          - non-numeric  -> fill with empty string
        """
        numeric_cols     = df.select_dtypes(include=[np.number]).columns
        non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns

        for col in numeric_cols:
            if df[col].isnull().any():
                median = df[col].median()
                df[col] = df[col].fillna(median)
                logger.debug(f"Filled remaining NaN in '{col}' with median={median:.4f}")

        for col in non_numeric_cols:
            if df[col].isnull().any():
                df[col] = df[col].fillna("")

        return df
