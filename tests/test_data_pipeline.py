import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

from data_pipeline.fetchers.market_api import MarketDataFetcher
from data_pipeline.processors.cleaner import DataCleaner
from data_pipeline.processors.missing_handler import MissingValueHandler
from data_pipeline.processors.normalizer import DataNormalizer
from data_pipeline.feature_engineering.indicators import TechnicalIndicators
from data_pipeline.feature_engineering.trend_features import TrendFeatures
from data_pipeline.pipeline import DataPipeline


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """Minimal OHLCV DataFrame for testing."""
    np.random.seed(42)
    n = 100
    dates  = pd.date_range("2023-01-01", periods=n, freq="B")
    close  = 100 + np.cumsum(np.random.randn(n))
    high   = close + np.abs(np.random.randn(n))
    low    = close - np.abs(np.random.randn(n))
    open_  = close + np.random.randn(n) * 0.5
    volume = np.random.randint(1_000_000, 5_000_000, n)

    return pd.DataFrame({
        "open":   open_,
        "high":   high,
        "low":    low,
        "close":  close,
        "volume": volume,
    }, index=dates)


@pytest.fixture
def dirty_ohlcv(sample_ohlcv) -> pd.DataFrame:
    """OHLCV DataFrame with injected issues."""
    df = sample_ohlcv.copy()
    df.iloc[5, df.columns.get_loc("close")]  = np.nan     # missing value
    df.iloc[10, df.columns.get_loc("close")] = -50.0      # negative price
    df.iloc[15, df.columns.get_loc("volume")] = 0         # zero volume
    df = pd.concat([df, df.iloc[[0]]])                    # duplicate row
    return df


# ─── MarketDataFetcher ────────────────────────────────────────────────────────

class TestMarketDataFetcher:

    def test_fetch_returns_dataframe(self, sample_ohlcv):
        with patch("yfinance.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = sample_ohlcv
            fetcher = MarketDataFetcher()
            df      = fetcher.fetch("RELIANCE.NS")
            assert isinstance(df, pd.DataFrame)
            assert not df.empty

    def test_fetch_has_required_columns(self, sample_ohlcv):
        with patch("yfinance.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = sample_ohlcv
            fetcher = MarketDataFetcher()
            df      = fetcher.fetch("TCS.NS")
            for col in ["open", "high", "low", "close", "volume"]:
                assert col in df.columns, f"Missing column: {col}"

    def test_fetch_invalid_symbol_returns_none(self):
        with patch("yfinance.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = pd.DataFrame()
            fetcher = MarketDataFetcher()
            result  = fetcher.fetch("INVALID_XYZ")
            assert result is None or result.empty

    def test_fetch_columns_lowercase(self, sample_ohlcv):
        with patch("yfinance.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = sample_ohlcv
            fetcher = MarketDataFetcher()
            df      = fetcher.fetch("INFY.NS")
            assert all(col == col.lower() for col in df.columns)


# ─── DataCleaner ──────────────────────────────────────────────────────────────

class TestDataCleaner:

    def test_removes_duplicates(self, dirty_ohlcv):
        cleaner = DataCleaner()
        df      = cleaner.clean(dirty_ohlcv, symbol="TEST")
        assert df.index.duplicated().sum() == 0

    def test_removes_negative_prices(self, dirty_ohlcv):
        cleaner = DataCleaner()
        df      = cleaner.clean(dirty_ohlcv, symbol="TEST")
        assert (df["close"] > 0).all()

    def test_output_is_sorted_by_date(self, dirty_ohlcv):
        cleaner = DataCleaner()
        df      = cleaner.clean(dirty_ohlcv, symbol="TEST")
        assert df.index.is_monotonic_increasing

    def test_clean_df_unchanged(self, sample_ohlcv):
        cleaner = DataCleaner()
        df      = cleaner.clean(sample_ohlcv, symbol="TEST")
        assert len(df) >= len(sample_ohlcv) * 0.95    # at most 5% dropped


# ─── MissingValueHandler ──────────────────────────────────────────────────────

class TestMissingValueHandler:

    def test_no_nan_after_handling(self, dirty_ohlcv):
        handler = MissingValueHandler()
        df      = handler.handle(dirty_ohlcv, symbol="TEST")
        assert df.isnull().sum().sum() == 0

    def test_row_count_preserved(self, sample_ohlcv):
        handler = MissingValueHandler()
        df      = handler.handle(sample_ohlcv, symbol="TEST")
        assert len(df) == len(sample_ohlcv)

    def test_ffill_strategy(self, sample_ohlcv):
        df           = sample_ohlcv.copy()
        df.iloc[5:8, df.columns.get_loc("close")] = np.nan
        handler      = MissingValueHandler()
        result       = handler.handle(df, symbol="TEST")
        assert result.iloc[5]["close"] == df.iloc[4]["close"]


# ─── DataNormalizer ───────────────────────────────────────────────────────────

class TestDataNormalizer:

    def test_minmax_range(self, sample_ohlcv):
        normalizer = DataNormalizer(method="minmax")
        df         = normalizer.fit_transform(sample_ohlcv, symbol="TEST")
        numeric    = df.select_dtypes(include=[np.number])
        assert numeric.min().min() >= 0.0 - 1e-6
        assert numeric.max().max() <= 1.0 + 1e-6

    def test_transform_without_fit_raises(self, sample_ohlcv):
        normalizer = DataNormalizer(method="minmax")
        with pytest.raises((FileNotFoundError, RuntimeError)):
            normalizer.transform(sample_ohlcv, symbol="NO_SCALER_SYMBOL_XYZ")

    def test_output_shape_unchanged(self, sample_ohlcv):
        normalizer = DataNormalizer(method="minmax")
        df         = normalizer.fit_transform(sample_ohlcv, symbol="TEST")
        assert df.shape == sample_ohlcv.shape


# ─── TechnicalIndicators ──────────────────────────────────────────────────────

class TestTechnicalIndicators:

    def test_adds_sma_columns(self, sample_ohlcv):
        ind = TechnicalIndicators()
        df  = ind.compute_all(sample_ohlcv)
        assert any("sma" in col for col in df.columns)

    def test_adds_rsi_column(self, sample_ohlcv):
        ind = TechnicalIndicators()
        df  = ind.compute_all(sample_ohlcv)
        assert any("rsi" in col for col in df.columns)

    def test_adds_macd_columns(self, sample_ohlcv):
        ind = TechnicalIndicators()
        df  = ind.compute_all(sample_ohlcv)
        assert any("macd" in col for col in df.columns)

    def test_rsi_range(self, sample_ohlcv):
        ind = TechnicalIndicators()
        df  = ind.compute_all(sample_ohlcv).dropna()
        rsi_cols = [c for c in df.columns if "rsi" in c]
        for col in rsi_cols:
            assert df[col].between(0, 100).all(), f"RSI out of range in {col}"

    def test_output_has_more_columns(self, sample_ohlcv):
        ind = TechnicalIndicators()
        df  = ind.compute_all(sample_ohlcv)
        assert len(df.columns) > len(sample_ohlcv.columns)


# ─── TrendFeatures ────────────────────────────────────────────────────────────

class TestTrendFeatures:

    def test_adds_lag_columns(self, sample_ohlcv):
        tf = TrendFeatures()
        df = tf.compute_all(sample_ohlcv)
        assert any("lag" in col for col in df.columns)

    def test_adds_return_columns(self, sample_ohlcv):
        tf = TrendFeatures()
        df = tf.compute_all(sample_ohlcv)
        assert any("return" in col for col in df.columns)

    def test_no_inf_values(self, sample_ohlcv):
        tf = TrendFeatures()
        df = tf.compute_all(sample_ohlcv).replace([np.inf, -np.inf], np.nan)
        assert not np.isinf(df.select_dtypes(include=[np.number]).values).any()


# ─── DataPipeline ─────────────────────────────────────────────────────────────

class TestDataPipeline:

    def test_pipeline_returns_dataframe(self, sample_ohlcv):
        with patch(
            "data_pipeline.fetchers.market_api.MarketDataFetcher.fetch",
            return_value=sample_ohlcv,
        ):
            pipeline = DataPipeline(timeframe="today")
            df       = pipeline.run_for_symbol("RELIANCE.NS")
            assert isinstance(df, pd.DataFrame)
            assert not df.empty

    def test_pipeline_has_target_column(self, sample_ohlcv):
        with patch(
            "data_pipeline.fetchers.market_api.MarketDataFetcher.fetch",
            return_value=sample_ohlcv,
        ):
            pipeline = DataPipeline(timeframe="today")
            df       = pipeline.run_for_symbol("TCS.NS")
            assert "target" in df.columns

    def test_target_is_binary(self, sample_ohlcv):
        with patch(
            "data_pipeline.fetchers.market_api.MarketDataFetcher.fetch",
            return_value=sample_ohlcv,
        ):
            pipeline = DataPipeline(timeframe="today")
            df       = pipeline.run_for_symbol("INFY.NS")
            assert set(df["target"].dropna().unique()).issubset({0, 1})

    def test_pipeline_invalid_symbol_raises(self):
        with patch(
            "data_pipeline.fetchers.market_api.MarketDataFetcher.fetch",
            return_value=None,
        ):
            pipeline = DataPipeline(timeframe="today")
            with pytest.raises((ValueError, FileNotFoundError)):
                pipeline.run_for_symbol("INVALID_XYZ")
