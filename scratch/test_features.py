import pandas as pd
import numpy as np
from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures

# Create a mock dataframe with all potential columns
cols = [
    "open", "high", "low", "close", "volume", "symbol", "target",
    "rsi", "macd", "macd_signal", "macd_hist", "bb_upper", "bb_lower", "bb_mid", "bb_width", "bb_pct",
    "ema_20", "ema_50", "ema_cross", "atr", "atr_pct", "obv", "vwap", "vwap_diff", "stoch_k", "stoch_d", "williams_r", "roc"
]
# Add lag returns
for i in [1, 3, 5, 10, 20]: cols.append(f"return_lag_{i}")
# Add rolling stats
for w in [5, 10, 20, 50]:
    cols.extend([f"roll_mean_{w}", f"roll_std_{w}", f"roll_max_{w}", f"roll_min_{w}", f"roll_range_{w}"])
# Add slope
for w in [10, 20, 50]: cols.append(f"slope_{w}")
# Add price position
for w in [10, 20, 52]: cols.append(f"price_position_{w}")
cols.extend(["dist_52w_high", "dist_52w_low"])
# Add candle
cols.extend(["candle_body", "candle_body_pct", "candle_direction", "upper_wick", "lower_wick", "upper_wick_pct", "lower_wick_pct", "is_doji"])
# Add volume
cols.extend(["volume_sma_20", "volume_ratio", "volume_change", "pv_divergence"])
# Add context
cols.extend(["symbol_id", "sector_id"])
# Add calendar
cols.extend(["day_of_week", "day_of_month", "week_of_year", "month", "quarter", "year", "is_month_start", "is_month_end", "is_quarter_start", "is_quarter_end", "is_year_start", "is_year_end"])
cols.extend(["is_monday", "is_friday", "week_position", "days_to_month_end"])
cols.extend(["dow_sin", "dow_cos", "month_sin", "month_cos", "dom_sin", "dom_cos", "quarter_sin", "quarter_cos"])
# Add macro
for m in ["fed_funds_rate", "cpi", "gdp_growth", "unemployment_rate", "treasury_10y", "treasury_2y", "vix"]:
    cols.append(f"macro_{m}")

df = pd.DataFrame(np.zeros((10, len(cols))), columns=cols)
tf = TimeframeFeatures()

for timeframe in ["today", "weekly", "monthly", "quarterly", "yearly"]:
    result = tf.select_features_for_timeframe(df, timeframe)
    print(f"Timeframe: {timeframe} -> Columns: {len(result.columns)} (Target in? {'target' in result.columns})")
