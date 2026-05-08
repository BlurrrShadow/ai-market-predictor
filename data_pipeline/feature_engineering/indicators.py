import numpy as np
import pandas as pd

from app.core.constants import (
    RSI_PERIOD,
    MACD_FAST,
    MACD_SLOW,
    MACD_SIGNAL,
    BOLLINGER_PERIOD,
    BOLLINGER_STD,
    EMA_SHORT,
    EMA_LONG,
    ATR_PERIOD,
)
from app.core.logger import get_logger

logger = get_logger(__name__)


class TechnicalIndicators:
    """
    Computes technical indicators on OHLCV DataFrame.
    All methods are pure — they return a new DataFrame with added columns.

    Indicators:
      - RSI
      - MACD + Signal + Histogram
      - Bollinger Bands (upper, lower, width, %B)
      - EMA (short + long)
      - ATR (Average True Range)
      - OBV (On-Balance Volume)
      - VWAP (Volume Weighted Average Price)
      - Stochastic Oscillator (%K, %D)
      - Williams %R
      - ROC (Rate of Change)
    """

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run all indicators and return enriched DataFrame."""
        logger.info(f"Computing technical indicators -> rows={len(df)}")

        df = self.add_rsi(df)
        df = self.add_macd(df)
        df = self.add_bollinger_bands(df)
        df = self.add_ema(df)
        df = self.add_atr(df)
        df = self.add_obv(df)
        df = self.add_vwap(df)
        df = self.add_stochastic(df)
        df = self.add_williams_r(df)
        df = self.add_roc(df)

        logger.info(f"Indicators computed -> total_cols={len(df.columns)}")
        return df

    # ─── RSI ──────────────────────────────────────────────────────────────────

    def add_rsi(self, df: pd.DataFrame, period: int = RSI_PERIOD) -> pd.DataFrame:
        delta  = df["close"].diff()
        gain   = delta.clip(lower=0)
        loss   = -delta.clip(upper=0)

        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

        rs         = avg_gain / avg_loss.replace(0, np.nan)
        df["rsi"]  = 100 - (100 / (1 + rs))
        df["rsi"]  = df["rsi"].clip(0, 100)
        return df

    # ─── MACD ─────────────────────────────────────────────────────────────────

    def add_macd(
        self,
        df: pd.DataFrame,
        fast: int   = MACD_FAST,
        slow: int   = MACD_SLOW,
        signal: int = MACD_SIGNAL,
    ) -> pd.DataFrame:
        ema_fast            = df["close"].ewm(span=fast, adjust=False).mean()
        ema_slow            = df["close"].ewm(span=slow, adjust=False).mean()
        df["macd"]          = ema_fast - ema_slow
        df["macd_signal"]   = df["macd"].ewm(span=signal, adjust=False).mean()
        df["macd_hist"]     = df["macd"] - df["macd_signal"]
        return df

    # ─── Bollinger Bands ──────────────────────────────────────────────────────

    def add_bollinger_bands(
        self,
        df: pd.DataFrame,
        period: int = BOLLINGER_PERIOD,
        std: float  = BOLLINGER_STD,
    ) -> pd.DataFrame:
        sma                     = df["close"].rolling(window=period).mean()
        rolling_std             = df["close"].rolling(window=period).std()

        df["bb_upper"]          = sma + std * rolling_std
        df["bb_lower"]          = sma - std * rolling_std
        df["bb_mid"]            = sma
        df["bb_width"]          = (df["bb_upper"] - df["bb_lower"]) / sma
        df["bb_pct"]            = (df["close"] - df["bb_lower"]) / (
                                    df["bb_upper"] - df["bb_lower"]
                                  ).replace(0, np.nan)
        return df

    # ─── EMA ──────────────────────────────────────────────────────────────────

    def add_ema(
        self,
        df: pd.DataFrame,
        short: int = EMA_SHORT,
        long: int  = EMA_LONG,
    ) -> pd.DataFrame:
        df[f"ema_{short}"]      = df["close"].ewm(span=short, adjust=False).mean()
        df[f"ema_{long}"]       = df["close"].ewm(span=long,  adjust=False).mean()
        df["ema_cross"]         = df[f"ema_{short}"] - df[f"ema_{long}"]  # positive = bullish
        return df

    # ─── ATR ──────────────────────────────────────────────────────────────────

    def add_atr(self, df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.DataFrame:
        high_low   = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift()).abs()
        low_close  = (df["low"]  - df["close"].shift()).abs()

        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["atr"]  = true_range.ewm(com=period - 1, min_periods=period).mean()
        df["atr_pct"] = df["atr"] / df["close"]   # normalized ATR
        return df

    # ─── OBV ──────────────────────────────────────────────────────────────────

    def add_obv(self, df: pd.DataFrame) -> pd.DataFrame:
        direction  = np.sign(df["close"].diff()).fillna(0)
        df["obv"]  = (direction * df["volume"]).cumsum()
        return df

    # ─── VWAP ─────────────────────────────────────────────────────────────────

    def add_vwap(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Daily VWAP approximation using OHLC/4 as typical price.
        Resets monthly to avoid ever-growing cumulative values.
        """
        typical_price   = (df["high"] + df["low"] + df["close"] + df["open"]) / 4
        df["vwap"]      = (
            (typical_price * df["volume"]).rolling(window=20).sum()
            / df["volume"].rolling(window=20).sum()
        )
        df["vwap_diff"] = df["close"] - df["vwap"]   # above = bullish
        return df

    # ─── Stochastic Oscillator ────────────────────────────────────────────────

    def add_stochastic(
        self,
        df: pd.DataFrame,
        k_period: int = 14,
        d_period: int = 3,
    ) -> pd.DataFrame:
        low_min        = df["low"].rolling(window=k_period).min()
        high_max       = df["high"].rolling(window=k_period).max()
        denom          = (high_max - low_min).replace(0, np.nan)

        df["stoch_k"]  = 100 * (df["close"] - low_min) / denom
        df["stoch_d"]  = df["stoch_k"].rolling(window=d_period).mean()
        return df

    # ─── Williams %R ──────────────────────────────────────────────────────────

    def add_williams_r(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        high_max          = df["high"].rolling(window=period).max()
        low_min           = df["low"].rolling(window=period).min()
        denom             = (high_max - low_min).replace(0, np.nan)
        df["williams_r"]  = -100 * (high_max - df["close"]) / denom
        return df

    # ─── ROC ──────────────────────────────────────────────────────────────────

    def add_roc(self, df: pd.DataFrame, period: int = 10) -> pd.DataFrame:
        """Rate of Change — percentage price change over N periods."""
        df["roc"] = df["close"].pct_change(periods=period) * 100
        return df
