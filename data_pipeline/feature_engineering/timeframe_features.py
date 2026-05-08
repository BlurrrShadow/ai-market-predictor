import numpy as np
import pandas as pd

from app.core.logger import get_logger

logger = get_logger(__name__)


class TimeframeFeatures:
    """
    Adds time-based and calendar features to a DataFrame.
    Also provides timeframe-specific feature selection and
    sequence building for LSTM/Transformer models.
    """

    # ─── Public API ───────────────────────────────────────────────────────────

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"Computing timeframe features -> rows={len(df)}")

        df = self.add_calendar_features(df)
        df = self.add_session_features(df)
        df = self.add_cyclical_encoding(df)

        logger.info(f"Timeframe features computed -> total_cols={len(df.columns)}")
        return df

    # ─── Calendar Features ────────────────────────────────────────────────────

    def add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Raw calendar features from DatetimeIndex:
          - day of week (0=Mon, 6=Sun)
          - day of month
          - week of year
          - month
          - quarter
          - year
          - is_month_start / end
          - is_quarter_start / end
        """
        idx = df.index

        df["day_of_week"]        = idx.dayofweek
        df["day_of_month"]       = idx.day
        df["week_of_year"]       = idx.isocalendar().week.astype(int)
        df["month"]              = idx.month
        df["quarter"]            = idx.quarter
        df["year"]               = idx.year
        df["is_month_start"]     = idx.is_month_start.astype(int)
        df["is_month_end"]       = idx.is_month_end.astype(int)
        df["is_quarter_start"]   = idx.is_quarter_start.astype(int)
        df["is_quarter_end"]     = idx.is_quarter_end.astype(int)
        df["is_year_start"]      = idx.is_year_start.astype(int)
        df["is_year_end"]        = idx.is_year_end.astype(int)

        return df

    # ─── Session Features ─────────────────────────────────────────────────────

    def add_session_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Market session context:
          - days since last Monday (week position)
          - is Monday / Friday (known volatility patterns)
          - days to month end
        """
        idx = df.index

        df["is_monday"]          = (idx.dayofweek == 0).astype(int)
        df["is_friday"]          = (idx.dayofweek == 4).astype(int)
        df["week_position"]      = idx.dayofweek / 4.0         # 0.0 to 1.0

        # Days to next month end (approx)
        days_in_month            = idx.days_in_month
        df["days_to_month_end"]  = days_in_month - idx.day

        return df

    # ─── Cyclical Encoding ────────────────────────────────────────────────────

    def add_cyclical_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode cyclical time features using sin/cos transformation.
        This correctly represents that Dec->Jan and Mon->Tue are adjacent,
        which raw integers fail to capture for ML models.
        """
        # Day of week (0–6)
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        # Month (1–12)
        df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
        df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)

        # Day of month (1–31)
        df["dom_sin"] = np.sin(2 * np.pi * (df["day_of_month"] - 1) / 31)
        df["dom_cos"] = np.cos(2 * np.pi * (df["day_of_month"] - 1) / 31)

        # Quarter (1–4)
        df["quarter_sin"] = np.sin(2 * np.pi * (df["quarter"] - 1) / 4)
        df["quarter_cos"] = np.cos(2 * np.pi * (df["quarter"] - 1) / 4)

        return df

    # ─── Timeframe Selectors ──────────────────────────────────────────────────

    def select_features_for_timeframe(
        self,
        df: pd.DataFrame,
        timeframe: str,
    ) -> pd.DataFrame:
        """
        Returns only the feature columns relevant to a given timeframe.
        Drops symbol (string) + raw OHLCV from feature set.
        Keeps symbol_id and sector_id as model input features.
        NOTE: target is NOT dropped here to ensure training sets remain complete.
        """
        drop_always = ["symbol", "open", "high", "low", "close", "volume"]
        drop_cols   = [c for c in drop_always if c in df.columns]

        # ── 1. Timeframe-Specific Pruning (Garbage/Redundant) ─────────────────
        pruning_map = {
            "today": [
                "macd_signal", "bb_lower", "bb_mid", "ema_50", "vwap", 
                "return_lag_10", "roll_mean_5", "roll_min_5", "roll_mean_10", 
                "roll_max_10", "roll_min_10", "roll_mean_20", "roll_max_20", 
                "roll_min_20", "roll_min_50", "month", "quarter", 
                "week_position", "days_to_month_end", "is_monday", "is_month_end", 
                "is_month_start", "symbol_id", "sector_id"
            ],
            "weekly": [
                 "candle_direction", "is_year_end", "is_monday", "is_quarter_end", 
                 "is_month_start", "quarter", "is_year_start", "is_friday"
            ],
            "monthly": [
                "return_lag_10", "return_lag_1", "williams_r", "is_doji", 
                "candle_direction", "week_position", "is_friday", "is_monday", 
                "is_year_end", "is_year_start", "is_quarter_end", "quarter", 
                "is_month_start", "dow_cos"
            ]
        }
        
        # Macro features were garbage across all timeframes in the analysis
        common_garbage = [
            "macro_fed_funds_rate", "macro_cpi", "macro_gdp_growth", 
            "macro_unemployment_rate", "macro_treasury_10y", 
            "macro_treasury_2y", "macro_vix"
        ]

        # Add common garbage
        drop_cols.extend([c for c in common_garbage if c in df.columns])
        
        # Add timeframe specific garbage
        if timeframe in pruning_map and timeframe != "monthly":
            specific_garbage = pruning_map[timeframe]
            drop_cols.extend([c for c in specific_garbage if c in df.columns])

        # ── 1.5 Aggressive Pruning for Monthly (Top 40) ───────────────────────
        if timeframe == "monthly":
            # Keep only top 40 most important features + weekly trend (return_lag_5)
            top_40 = [
                "year", "week_of_year", "month", "roll_max_10", "roll_min_20", 
                "sector_id", "quarter_sin", "roll_min_50", "roll_max_20", "ema_50",
                "roll_min_5", "bb_mid", "symbol_id", "roll_max_50", "atr", 
                "vwap", "ema_cross", "roll_mean_20", "month_cos", "ema_20",
                "roll_max_5", "price_position_52", "roll_std_50", "roll_mean_50", "obv", 
                "dist_52w_high", "macd_signal", "atr_pct", "bb_lower", "bb_upper",
                "roll_range_50", "quarter_cos", "macd", "volume_sma_20", "slope_50",
                "roll_std_20", "dist_52w_low", "roll_range_20", "month_sin", "slope_20",
                "return_lag_5", "target"
            ]
            # Drop anything NOT in the top 40 list (except symbol/metadata which are handled later)
            aggressive_drop = [c for c in df.columns if c not in top_40 and c not in drop_always]
            drop_cols.extend(aggressive_drop)
            logger.debug(f"Applied aggressive pruning for monthly -> dropped {len(aggressive_drop)} extra features")

        # ── 2. Horizon-based Pruning (Long vs Short term) ─────────────────────
        # For short-term, drop long-horizon features
        if timeframe == "today":
            long_cols = [c for c in df.columns if any(
                tag in c for tag in ["slope_50", "roll_mean_50", "roll_std_50", "yearly"]
            )]
            drop_cols.extend(long_cols)

        # For long-term, drop noisy short-term features
        elif timeframe in ("quarterly", "yearly"):
            short_cols = [c for c in df.columns if any(
                tag in c for tag in ["lag_1", "lag_3", "stoch", "williams"]
            )]
            drop_cols.extend(short_cols)

        feature_cols = [c for c in df.columns if c not in drop_cols]
        return df[feature_cols]

    # ─── Sequence Builder (LSTM / Transformer) ────────────────────────────────

    def build_sequences(
        self,
        df: pd.DataFrame,
        sequence_length: int,
        target_col: str = "target",
        include_dates: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Converts flat DataFrame into 3D sequences for LSTM/Transformer.

        Returns:
            X -> shape (n_samples, sequence_length, n_features)
            y -> shape (n_samples,)
            dates -> shape (n_samples,) if include_dates=True, else None
        """
        # Ensure we drop any rows with NaN targets (the end of the file)
        df = df.dropna(subset=[target_col])
        
        feature_cols = [c for c in df.columns if c != target_col]
        data         = df[feature_cols].values
        targets      = df[target_col].values
        dates_idx    = df.index.values

        X, y, dates = [], [], []
        # We start from sequence_length - 1 so that the sequence includes the current row 'i'
        # and 'y' is the target for that same row.
        for i in range(sequence_length - 1, len(data)):
            # Sequence includes rows [i - sequence_length + 1] to [i] (inclusive)
            # This ensures the model sees the "Current" state before predicting the future.
            X.append(data[i - sequence_length + 1 : i + 1])
            y.append(targets[i])
            if include_dates:
                dates.append(dates_idx[i])

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)
        dates = np.array(dates) if include_dates else None

        logger.info(
            f"Sequences built -> "
            f"X.shape={X.shape} y.shape={y.shape} "
            f"seq_len={sequence_length} "
            f"include_dates={include_dates}"
        )
        return X, y, dates
