import numpy as np
import pandas as pd
from typing import Optional

from app.core.config import get_model_for_timeframe, get_model_params, get_fetch_config
from app.core.constants import (
    TIMEFRAMES,
    MODEL_XGBOOST,
    MODEL_LSTM,
    MODEL_TRANSFORMER,
)
from app.core.logger import get_logger

logger = get_logger(__name__)


class TimeframeHandler:
    """
    Builds inference-ready feature vectors per timeframe.

    Each timeframe has different:
      - Lookback window (how much history to fetch)
      - Feature selection (which columns to keep)
      - Output shape (flat array for XGBoost, sequence for LSTM)

    Used by PredictionService to get features before model inference.
    """

    # How many days of history to fetch per timeframe
    LOOKBACK_MAP = {
        "today":     7 + 730,
        "weekly":    30 + 730,
        "monthly":   90 + 2555, # 7 years
        "quarterly": 365 + 730,
        "yearly":    1825 + 730,
    }

    def __init__(self):
        self.fetch_cfg = get_fetch_config()

    # ─── Public API ───────────────────────────────────────────────────────────

    async def build_features(
        self,
        symbol:    str,
        timeframe: str,
    ) -> np.ndarray:
        """
        Main entry point — fetches live data and builds
        RAW feature array for the given symbol + timeframe.
        
        Normalization is now handled at the prediction stage using model-specific scalers.

        Returns:
            np.ndarray of shape:
              - (n_features,)              for XGBoost  (flat)
              - (seq_len, n_features)      for LSTM/Transformer (sequence)
        """
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"Invalid timeframe: {timeframe}")

        model_name = get_model_for_timeframe(timeframe)
        lookback   = self.LOOKBACK_MAP.get(timeframe, 200)

        logger.info(
            f"Building raw features -> "
            f"symbol={symbol} "
            f"timeframe={timeframe} "
            f"model={model_name} "
            f"lookback={lookback}d"
        )

        # ── 1. Fetch latest market data ───────────────────────────────────────
        df = await self._fetch_live(symbol, lookback, timeframe)

        # ── 2. Run full feature pipeline (WITHOUT normalization) ──────────────
        df = self._run_feature_pipeline(df, symbol, timeframe)

        # ── 3. Shape for model type ───────────────────────────────────────────
        if model_name in (MODEL_LSTM, MODEL_TRANSFORMER):
            features = self._build_sequence(df, model_name)
        else:
            features = self._build_flat(df)

        logger.info(
            f"Raw features ready -> "
            f"symbol={symbol} "
            f"timeframe={timeframe} "
            f"shape={np.array(features).shape}"
        )
        return features

    def get_lookback(self, timeframe: str) -> int:
        """Returns lookback window in days for a given timeframe."""
        return self.LOOKBACK_MAP.get(timeframe, 200)

    # ─── Private: Data Fetching ───────────────────────────────────────────────

    async def _fetch_live(self, symbol: str, lookback: int, timeframe: str) -> pd.DataFrame:
        """
        Fetch latest OHLCV data for inference.
        Uses yfinance with period calculated from lookback days.
        """
        import asyncio
        from data_pipeline.fetchers.market_api import MarketDataFetcher
 
        fetcher = MarketDataFetcher()
        period  = self._days_to_period(lookback)
 
        loop = asyncio.get_event_loop()
        df   = await loop.run_in_executor(None, fetcher.fetch, symbol, timeframe, period)

        if df is None or df.empty:
            raise ValueError(f"No market data returned for {symbol}")

        logger.debug(f"Live data fetched -> symbol={symbol} rows={len(df)}")
        return df

    # ─── Private: Feature Pipeline ────────────────────────────────────────────

    def _run_feature_pipeline(
        self,
        df:        pd.DataFrame,
        symbol:    str,
        timeframe: str,
    ) -> pd.DataFrame:
        """
        Runs clean -> missing -> indicators -> trend (with symbol context)
        -> timeframe. Normalization is skipped here.
        """
        from data_pipeline.processors.cleaner import DataCleaner
        from data_pipeline.processors.missing_handler import MissingValueHandler
        from data_pipeline.feature_engineering.indicators import TechnicalIndicators
        from data_pipeline.feature_engineering.trend_features import TrendFeatures
        from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures

        # ── Clean ─────────────────────────────────────────────────────────────
        df = DataCleaner().clean(df, symbol=symbol)
        df = MissingValueHandler().handle(df, symbol=symbol)

        # ── Features ──────────────────────────────────────────────────────────
        df = TechnicalIndicators().compute_all(df)
        df = TrendFeatures().compute_all(df, timeframe=timeframe, symbol=symbol)
        tf = TimeframeFeatures()
        df = tf.compute_all(df)

        # ── Macro Data ────────────────────────────────────────────────────────
        from data_pipeline.fetchers.macro_api import MacroDataFetcher
        try:
            macro_snapshot = MacroDataFetcher().get_latest_snapshot()
            if macro_snapshot:
                for key, value in macro_snapshot.items():
                    df[f"macro_{key}"] = value
                logger.debug(f"Injected {len(macro_snapshot)} macro features into live data")
        except Exception as e:
            logger.warning(f"Macro injection failed for live inference: {e}")

        # ── Select features for timeframe ─────────────────────────────────────
        df = tf.select_features_for_timeframe(df, timeframe)
        
        # ── Drop target (not needed for inference and causes dropna to lose last row)
        if "target" in df.columns:
            df = df.drop(columns=["target"])
            logger.debug(f"Dropped 'target' column for inference")

        # ── Drop NaN rows ─────────────────────────────────────────────────────
        df = df.dropna()

        if df.empty:
            raise ValueError(
                f"No valid rows after feature engineering for {symbol}/{timeframe}"
            )

        return df

    # ─── Private: Output Shaping ──────────────────────────────────────────────

    def _build_flat(self, df: pd.DataFrame) -> np.ndarray:
        """
        Returns the LAST row as a flat feature vector for XGBoost.
        Shape: (n_features,)
        """
        latest = df.iloc[-1].values.astype(np.float32)
        logger.debug(f"Flat features -> shape={latest.shape}")
        return latest

    def _build_sequence(
        self,
        df:         pd.DataFrame,
        model_name: str,
    ) -> np.ndarray:
        """
        Returns last N rows as a sequence for LSTM/Transformer.
        Shape: (seq_len, n_features)
        """
        params  = get_model_params(model_name)
        seq_len = params.get("sequence_length", 60)

        if len(df) < seq_len:
            raise ValueError(
                f"Not enough rows for sequence: "
                f"got {len(df)}, need {seq_len}. "
                f"Increase lookback window or get more history."
            )

        sequence = df.iloc[-seq_len:].values.astype(np.float32)
        logger.debug(f"Sequence features -> shape={sequence.shape}")
        return sequence

    # ─── Private: Helpers ─────────────────────────────────────────────────────

    def _days_to_period(self, days: int) -> str:
        """Convert lookback days to yfinance period string."""
        if days <= 30:
            return "1mo"
        elif days <= 90:
            return "3mo"
        elif days <= 180:
            return "6mo"
        elif days <= 365:
            return "1y"
        elif days <= 730:
            return "2y"
        elif days <= 1825:
            return "5y"
        else:
            return "10y"
