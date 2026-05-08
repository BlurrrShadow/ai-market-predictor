import os
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import torch

# ── Ensure project root is in path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.model_loader import ModelLoader
from app.services.timeframe_handler import TimeframeHandler
from data_pipeline.fetchers.market_api import MarketDataFetcher
from app.core.logger import get_logger

logger = get_logger(__name__)

async def run_detailed_validation():
    stocks = ["INFY.NS", "SBIN.NS", "MARUTI.NS", "ADANIENT.NS"]
    loader = ModelLoader()
    fetcher = MarketDataFetcher()
    tf_handler = TimeframeHandler()
    
    print("\n" + "="*90)
    print(f"{'STOCK':<15} | {'TIMEFRAME':<10} | {'PREDICTION':<12} | {'ACTUAL':<12} | {'RESULT':<10}")
    print("-" * 90)

    for symbol in stocks:
        # Fetch full history for feature building
        # For sequence models, we need at least 60 days of history before the prediction date
        df_full = fetcher.fetch(symbol, start_date="2025-01-01", end_date="2026-05-06")
        
        # April 28 was our "Inference Day" (last Tuesday)
        # We slice data up to April 28 (inclusive)
        df_upto_apr28 = df_full.loc[:"2026-04-28"].copy()
        
        # --- [1] DAILY PREDICTION (for Apr 29) ---
        try:
            from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures
            tf_feat = TimeframeFeatures()
            
            # 1. Build features from the sliced dataframe
            feat_df = tf_handler._run_feature_pipeline(df_upto_apr28.copy(), symbol, "today")
            feat_df = tf_feat.select_features_for_timeframe(feat_df, "today")
            if "target" in feat_df.columns: feat_df = feat_df.drop(columns=["target"])
            
            features = tf_handler._build_flat(feat_df)
            
            # 2. Load model
            model_today, model_name = loader.load("today")
            
            # 3. Scale
            if hasattr(model_today, "scaler"):
                features = model_today.scaler.transform(features.reshape(1, -1))
            
            # 4. Predict
            pred_prob = model_today.predict_proba(features.reshape(1, -1))[0]
            pred_signal = "UP" if pred_prob[1] > 0.5 else "DOWN"
            
            # 5. Actual
            apr_28_close = df_full.loc["2026-04-28", "close"]
            apr_29_close = df_full.loc["2026-04-29", "close"]
            actual_signal = "UP" if apr_29_close > apr_28_close else "DOWN"
            
            result = "CORRECT" if pred_signal == actual_signal else "WRONG"
            print(f"{symbol:<15} | {'Today':<10} | {pred_signal:<12} | {actual_signal:<12} | {result:<10}")
            
        except Exception as e:
            print(f"{symbol:<15} | {'Today':<10} | ERROR: {str(e)[:40]}")

        # --- [2] WEEKLY PREDICTION (for May 5) ---
        try:
            from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures
            tf_feat = TimeframeFeatures()
            
            # 1. Build features
            feat_df = tf_handler._run_feature_pipeline(df_upto_apr28.copy(), symbol, "weekly")
            feat_df = tf_feat.select_features_for_timeframe(feat_df, "weekly")
            if "target" in feat_df.columns: feat_df = feat_df.drop(columns=["target"])
            
            # 2. Load model
            model_weekly, model_name = loader.load("weekly")
            
            # 3. Build sequence and expand dims for batch
            features = tf_handler._build_sequence(feat_df, model_name)
            features = np.expand_dims(features, axis=0) # Add batch dim
            
            # 4. Scale sequence
            if hasattr(model_weekly, "scaler"):
                s1, s2, s3 = features.shape
                features_flat = features.reshape(-1, s3)
                features_scaled = model_weekly.scaler.transform(features_flat)
                features = features_scaled.reshape(s1, s2, s3)
            
            # 5. Predict
            # LSTM predict returns array of indices [0, 1]
            pred_indices = model_weekly.predict(features)
            pred_idx = pred_indices[0]
            pred_signal = "UP" if pred_idx == 1 else "DOWN"
            
            # 6. Actual
            available_dates = df_full.index.strftime('%Y-%m-%d').tolist()
            may_05_list = [d for d in available_dates if d >= "2026-05-05"]
            may_05 = may_05_list[0] if may_05_list else available_dates[-1]
            
            may_05_close = df_full.loc[may_05, "close"]
            actual_signal = "UP" if may_05_close > apr_28_close else "DOWN"
            
            result = "CORRECT" if pred_signal == actual_signal else "WRONG"
            print(f"{symbol:<15} | {'Weekly':<10} | {pred_signal:<12} | {actual_signal:<12} | {result:<10}")
            
        except Exception as e:
             # print(f"{symbol:<15} | {'Weekly':<10} | ERROR: {str(e)[:40]}")
             import traceback
             error_msg = traceback.format_exc().splitlines()[-1]
             print(f"{symbol:<15} | {'Weekly':<10} | ERROR: {error_msg}")

    print("="*90)

if __name__ == "__main__":
    import asyncio
    asyncio.run(run_detailed_validation())
