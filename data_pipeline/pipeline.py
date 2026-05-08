from os import path

import pandas as pd
from pathlib import Path
from typing import Optional

from app.core.config import get_pipeline_config, get_feature_config
from app.core.constants import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    FEATURES_DATA_DIR,
    DATASETS_DATA_DIR,
)
from app.core.logger import get_logger

from data_pipeline.fetchers.market_api import MarketDataFetcher
from data_pipeline.fetchers.news_api import NewsDataFetcher
from data_pipeline.fetchers.macro_api import MacroDataFetcher
from data_pipeline.processors.cleaner import DataCleaner
from data_pipeline.processors.normalizer import DataNormalizer
from data_pipeline.processors.missing_handler import MissingValueHandler
from data_pipeline.feature_engineering.indicators import TechnicalIndicators
from data_pipeline.feature_engineering.trend_features import TrendFeatures
from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures

logger = get_logger(__name__)


class DataPipeline:
    """
    Orchestrates the full data pipeline:

    fetch -> clean -> handle missing -> indicators
        -> trend features -> timeframe features
        -> normalize -> save dataset

    One pipeline instance handles all symbols.
    Call run() for full pipeline or run_for_symbol() for a single symbol.
    """

    def __init__(self, timeframe: str = "today"):
        self.timeframe   = timeframe
        self.cfg         = get_pipeline_config()
        
        from app.core.config import get_symbols
        self.symbols     = self.cfg.get("fetch", {}).get("symbols") or get_symbols()

        # ── Components ────────────────────────────────────────────────────────
        self.market_fetcher  = MarketDataFetcher()
        self.news_fetcher    = NewsDataFetcher()
        self.macro_fetcher   = MacroDataFetcher()
        self.cleaner         = DataCleaner()
        self.missing_handler = MissingValueHandler()
        self.normalizer      = DataNormalizer(method="minmax")
        self.indicators      = TechnicalIndicators()
        self.trend           = TrendFeatures()
        self.timeframe_feat  = TimeframeFeatures()

        # ── Ensure output dirs exist ───────────────────────────────────────────
        for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FEATURES_DATA_DIR, DATASETS_DATA_DIR]:
            d.mkdir(parents=True, exist_ok=True)

    # ─── Public API ───────────────────────────────────────────────────────────

    def run(self, use_cache: bool = False) -> dict[str, pd.DataFrame]:
        """
        Run full pipeline for all symbols in pipeline_config.yaml.

        Args:
            use_cache: If True, skip fetching and use existing raw CSVs.

        Returns:
            dict of {symbol: final_dataset_df}
        """
        logger.info(
            f"Pipeline started -> "
            f"timeframe={self.timeframe} "
            f"symbols={self.symbols} "
            f"use_cache={use_cache}"
        )

        # ── Step 1: Fetch macro indicators (shared across all symbols) ────────
        macro_snapshot = self._fetch_macro()

        results = {}
        for symbol in self.symbols:
            try:
                df = self.run_for_symbol(
                    symbol=symbol,
                    use_cache=use_cache,
                    macro_snapshot=macro_snapshot,
                )
                results[symbol] = df
                logger.info(f"Pipeline complete for {symbol} -> rows={len(df)}")

            except Exception as e:
                logger.error(f"Pipeline failed for {symbol}: {e}", exc_info=True)

        logger.info(
            f"Pipeline finished -> "
            f"success={len(results)}/{len(self.symbols)}"
        )
        return results

    def run_for_symbol(
        self,
        symbol: str,
        use_cache: bool = False,
        macro_snapshot: Optional[dict] = None,
    ) -> pd.DataFrame:
        """
        Run full pipeline for a single symbol.

        Steps:
          1. Fetch market data
          2. Clean
          3. Handle missing values
          4. Save processed
          5. Compute indicators
          6. Compute trend features
          7. Compute timeframe features
          8. Inject macro snapshot
          9. Save features
          10. Normalize
          11. Select features for timeframe
          12. Drop NaNs introduced by indicators
          13. Save final dataset

        Returns final dataset DataFrame (normalized, feature-selected).
        """
        logger.info(f"Running pipeline -> symbol={symbol} timeframe={self.timeframe}")

        # ── 1. Fetch ──────────────────────────────────────────────────────────
        df = self._fetch_market(symbol, use_cache)

        # ── 2. Clean ──────────────────────────────────────────────────────────
        df = self.cleaner.clean(df, symbol=symbol)

        # ── 3. Handle missing ─────────────────────────────────────────────────
        df = self.missing_handler.handle(df, symbol=symbol)

        # ── 4. Save processed ─────────────────────────────────────────────────
        self._save(df, PROCESSED_DATA_DIR, symbol, suffix="processed")

        # ── 5. Technical indicators ───────────────────────────────────────────
        df = self.indicators.compute_all(df)

        # ── 6. Trend features (with symbol context) ────────────────────────────
        df = self.trend.compute_all(df, timeframe=self.timeframe, symbol=symbol)

        # ── 7. Timeframe features ─────────────────────────────────────────────
        df = self.timeframe_feat.compute_all(df)

        # ── 8. Inject macro snapshot ──────────────────────────────────────────
        if not macro_snapshot:
            macro_snapshot = self._fetch_macro()
            
        if macro_snapshot:
            for key, value in macro_snapshot.items():
                df[f"macro_{key}"] = value
            logger.debug(f"Injected {len(macro_snapshot)} macro features")

        # ── 9. Save features (pre-normalization) ──────────────────────────────
        self._save(df, FEATURES_DATA_DIR, symbol, suffix="features")

        # ── 10. Select features for timeframe ─────────────────────────────────
        feature_df = self.timeframe_feat.select_features_for_timeframe(
            df, self.timeframe
        )

        # ── 11. Normalize ─────────────────────────────────────────────────────
        # DISABLED at pipeline level to prevent future-look leakage.
        # Scaling now happens inside the Trainer after the data split.
        # feature_df = self.normalizer.fit_transform(...)

        # ── 12. Drop NaN rows (features only, keep latest even if target is unknown)
        before = len(feature_df)
        feature_cols = [c for c in feature_df.columns if c != "target"]
        feature_df = feature_df.dropna(subset=feature_cols)
        dropped = before - len(feature_df)
        if dropped:
            logger.debug(f"Dropped {dropped} NaN rows after feature engineering")

        # ── 13. Save final dataset ────────────────────────────────────────────
        self._save(feature_df, DATASETS_DATA_DIR, symbol, suffix=self.timeframe)

        return feature_df

    def load_dataset(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load a previously built dataset for a symbol + timeframe."""
        path = DATASETS_DATA_DIR / f"{symbol}_{self.timeframe}.csv"
        if not path.exists():
            logger.warning(f"No dataset found at {path}")
            return None
        df = pd.read_csv(path, index_col="date", parse_dates=True)
        logger.info(f"Loaded dataset -> {path} ({len(df)} rows)")
        return df

    def load_all_datasets(self) -> dict[str, pd.DataFrame]:
        """Load datasets for all configured symbols."""
        results = {}
        for symbol in self.symbols:
            df = self.load_dataset(symbol)
            if df is not None:
                results[symbol] = df
        return results

    def load_global_dataset(self) -> pd.DataFrame:
        """
        Load and merge ALL per-symbol datasets into a single DataFrame
        for global model training. Each row already has symbol_id and
        sector_id from the pipeline, so the model knows which stock it is.

        Returns:
            Combined DataFrame sorted by date, with all symbols stacked.
            Returns empty DataFrame if no datasets found.
        """
        from app.core.config import get_symbols
        symbols = get_symbols() if not self.symbols else self.symbols

        frames = []
        for symbol in symbols:
            df = self.load_dataset(symbol)
            if df is not None and not df.empty:
                frames.append(df)
                logger.debug(f"Global dataset: loaded {symbol} -> {len(df)} rows")
            else:
                logger.warning(f"Global dataset: no data for {symbol} — skipping")

        if not frames:
            logger.error("No datasets found for any symbol")
            return pd.DataFrame()

        combined = pd.concat(frames, axis=0)
        combined = combined.sort_index()  # sort by date across all symbols

        # ── Fit Global Scaler ─────────────────────────────────────────────────
        # This allows symbols without their own scalers (like BTC-USD in an India config)
        # to still be processed using global normalization parameters.
        try:
            exclude_cols = ["symbol", "target"]
            # Filter columns that should be scaled
            feature_cols = [c for c in combined.columns if c not in exclude_cols]
            
            logger.info(f"Fitting GLOBAL scaler for {self.timeframe} -> {len(feature_cols)} features")
            # DISABLED at pipeline level.
            # self.normalizer.fit_transform(...)
        except Exception as e:
            logger.warning(f"Could not fit GLOBAL scaler: {e}")

        logger.info(
            f"Global dataset built -> "
            f"symbols={len(frames)} "
            f"total_rows={len(combined)} "
            f"cols={len(combined.columns)}"
        )
        return combined

    # ─── Private Helpers ──────────────────────────────────────────────────────

    def _fetch_market(self, symbol: str, use_cache: bool) -> pd.DataFrame:
        """Fetch market data — from cache or live."""
        if use_cache:
            df = self.market_fetcher.load_cached(symbol)
            if df is not None:
                logger.debug(f"Using cached market data for {symbol}")
                return df
            logger.debug(f"Cache miss for {symbol} — fetching live")

        return self.market_fetcher.fetch(symbol, timeframe=self.timeframe)

    def _fetch_macro(self) -> dict:
        """
        Fetch all macro indicators and return latest snapshot.
        Gracefully returns empty dict on failure — macro is optional.
        """
        try:
            macro_snapshot = self.macro_fetcher.get_latest_snapshot()
            logger.info(f"Macro snapshot loaded -> {len(macro_snapshot)} indicators")
            return macro_snapshot
        except Exception as e:
            logger.warning(f"Macro fetch failed (non-critical): {e}")
            return {}

    def _save(
        self,
        df: pd.DataFrame,
        directory: Path,
        symbol: str,
        suffix: str,
    ):
        """Save DataFrame as CSV to the given directory."""
        path = directory / f"{symbol}_{suffix}.csv"
        df.index.name = df.index.name or "date"
        df.to_csv(path, index=True)
        logger.debug(f"Saved -> {path} ({len(df)} rows, {len(df.columns)} cols)")
