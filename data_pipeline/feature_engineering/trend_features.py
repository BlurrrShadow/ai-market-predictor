import numpy as np
import pandas as pd
from scipy.stats import linregress

from app.core.config import get_features_config
from app.core.logger import get_logger

logger = get_logger(__name__)


class TrendFeatures:
    """
    Computes trend-based features:
      - Price momentum (lag returns)
      - Rolling return statistics
      - Linear regression slope
      - Support / resistance levels
      - Candle patterns
      - Price position features
    """

    def __init__(self):
        cfg             = get_features_config()
        self.lag_periods = cfg.get("lag_periods", [1, 3, 5, 10, 20])

    # ─── Public API ───────────────────────────────────────────────────────────

    def compute_all(self, df: pd.DataFrame, timeframe: str = "today", symbol: str = None) -> pd.DataFrame:
        logger.info(f"Computing trend features -> rows={len(df)} symbol={symbol}")

        df = self.add_lag_returns(df)
        df = self.add_rolling_stats(df)
        df = self.add_regression_slope(df)
        df = self.add_price_position(df)
        df = self.add_candle_features(df)
        df = self.add_volume_features(df)

        # ── Context features (symbol + sector identity) ───────────────────────
        if symbol:
            df = self.add_context_features(df, symbol)

        df = self.add_target(df, timeframe=timeframe)

        logger.info(f"Trend features computed -> total_cols={len(df.columns)}")
        return df

    # ─── Context Features (Symbol + Sector Identity) ──────────────────────────

    def add_context_features(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """
        Adds symbol_id and sector_id columns so the global model
        can learn stock-specific and sector-level patterns.
        """
        from app.core.constants import get_symbol_id, get_sector_id
        df["symbol_id"] = get_symbol_id(symbol)
        df["sector_id"] = get_sector_id(symbol)
        return df

    # ─── Lag Returns ──────────────────────────────────────────────────────────

    def add_lag_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds lagged return columns for each period in lag_periods.
        e.g. return_lag_1 = (close[t] - close[t-1]) / close[t-1]
        """
        for lag in self.lag_periods:
            df[f"return_lag_{lag}"] = df["close"].pct_change(periods=lag)
        return df

    # ─── Rolling Stats ────────────────────────────────────────────────────────

    def add_rolling_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rolling mean, std, min, max of returns over multiple windows."""
        returns = df["close"].pct_change()

        for window in [5, 10, 20, 50]:
            df[f"roll_mean_{window}"]  = returns.rolling(window).mean()
            df[f"roll_std_{window}"]   = returns.rolling(window).std()
            df[f"roll_max_{window}"]   = df["close"].rolling(window).max()
            df[f"roll_min_{window}"]   = df["close"].rolling(window).min()
            df[f"roll_range_{window}"] = (
                df[f"roll_max_{window}"] - df[f"roll_min_{window}"]
            ) / df["close"]

        return df

    # ─── Regression Slope ─────────────────────────────────────────────────────

    def add_regression_slope(
        self,
        df: pd.DataFrame,
        windows: list = [10, 20, 50],
    ) -> pd.DataFrame:
        """
        Linear regression slope of close price over rolling window.
        Positive slope = uptrend, negative = downtrend.
        Normalized by mean price to make it comparable across symbols.
        """
        for window in windows:
            slopes = []
            x = np.arange(window)

            for i in range(len(df)):
                if i < window - 1:
                    slopes.append(np.nan)
                else:
                    y = df["close"].iloc[i - window + 1 : i + 1].values
                    try:
                        slope, *_ = linregress(x, y)
                        slopes.append(slope / np.mean(y))   # normalize
                    except Exception:
                        slopes.append(np.nan)

            df[f"slope_{window}"] = slopes

        return df

    # ─── Price Position ───────────────────────────────────────────────────────

    def add_price_position(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Where is close relative to recent range?
        0 = at recent low, 1 = at recent high
        """
        for window in [10, 20, 52]:
            high = df["close"].rolling(window).max()
            low  = df["close"].rolling(window).min()
            denom = (high - low).replace(0, np.nan)
            df[f"price_position_{window}"] = (df["close"] - low) / denom

        # Distance from 52-week high/low (percentage)
        high_52 = df["close"].rolling(252).max()
        low_52  = df["close"].rolling(252).min()
        df["dist_52w_high"] = (df["close"] - high_52) / high_52
        df["dist_52w_low"]  = (df["close"] - low_52)  / low_52

        return df

    # ─── Candle Features ──────────────────────────────────────────────────────

    def add_candle_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Candlestick-derived features:
          - body size (absolute + relative)
          - upper / lower wick sizes
          - candle direction (1 = bullish, -1 = bearish)
          - doji detection
        """
        body              = df["close"] - df["open"]
        candle_range      = (df["high"] - df["low"]).replace(0, np.nan)

        df["candle_body"]       = body
        df["candle_body_pct"]   = body / df["open"]
        df["candle_direction"]  = np.sign(body)
        df["upper_wick"]        = df["high"] - df[["open", "close"]].max(axis=1)
        df["lower_wick"]        = df[["open", "close"]].min(axis=1) - df["low"]
        df["upper_wick_pct"]    = df["upper_wick"] / candle_range
        df["lower_wick_pct"]    = df["lower_wick"] / candle_range
        df["is_doji"]           = (df["candle_body"].abs() / candle_range < 0.1).astype(int)

        return df

    # ─── Volume Features ──────────────────────────────────────────────────────

    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volume relative to rolling average — volume spikes signal momentum."""
        df["volume_sma_20"]     = df["volume"].rolling(20).mean()
        df["volume_ratio"]      = df["volume"] / df["volume_sma_20"].replace(0, np.nan)
        df["volume_change"]     = df["volume"].pct_change()

        # Price-volume divergence
        df["pv_divergence"]     = df["close"].pct_change() * df["volume_ratio"]

        return df

    # ─── Target Variable ──────────────────────────────────────────────────────

    def add_target(self, df: pd.DataFrame, timeframe: str = "today") -> pd.DataFrame:
        """
        Binary classification target:
          1 = price goes UP next `horizon` days
          0 = price goes DOWN or stays same

        NOTE: This must be the LAST step — shift looks forward.
        """
        horizon_map = {"today": 1, "weekly": 7, "monthly": 30, "quarterly": 90, "yearly": 365}
        horizon = horizon_map.get(timeframe, 1)
        future_return   = df["close"].pct_change(periods=horizon).shift(-horizon)
        df["target"]    = (future_return > 0).astype(int)
        return df
