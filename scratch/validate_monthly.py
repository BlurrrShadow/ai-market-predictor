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
from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures
from app.core.logger import get_logger

logger = get_logger(__name__)

async def run_monthly_validation():
    stocks = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
    loader = ModelLoader()
    fetcher = MarketDataFetcher()
    tf_handler = TimeframeHandler()
    tf_feat = TimeframeFeatures()
    
    print("\n" + "="*90)
    print(f"{'STOCK':<15} | {'MONTHLY PRED':<15} | {'CURRENT MOVE (8d)':<20} | {'PROGRESS'}")
    print("-" * 90)

    for symbol in stocks:
        # Fetch data up to today (May 6)
        df_full = fetcher.fetch(symbol, start_date="2020-01-01", end_date="2026-05-07")
        
        # April 28 was our "Inference Day"
        df_upto_apr28 = df_full.loc[:"2026-04-28"].copy()
        
        try:
            # 1. Build features (Using the new 10-year training style)
            feat_df = tf_handler._run_feature_pipeline(df_upto_apr28.copy(), symbol, "monthly")
            feat_df = tf_feat.select_features_for_timeframe(feat_df, "monthly")
            if "target" in feat_df.columns: feat_df = feat_df.drop(columns=["target"])
            
            # 2. Build sequence
            # Monthly model now uses sequence_length=20 (from model_config.yaml)
            # but we'll use the default or config value
            features = tf_handler._build_sequence(feat_df, "lstm")
            features = np.expand_dims(features, axis=0)
            
            # 3. Load Model and Scale
            model_monthly, model_name = loader.load("monthly")
            if hasattr(model_monthly, "scaler"):
                s1, s2, s3 = features.shape
                features_flat = features.reshape(-1, s3)
                features_scaled = model_monthly.scaler.transform(features_flat)
                features = features_scaled.reshape(s1, s2, s3)
            
            # 4. Predict
            pred_indices = model_monthly.predict(features)
            pred_idx = pred_indices[0]
            pred_signal = "UP" if pred_idx == 1 else "DOWN"
            
            # 5. Current Progress (Apr 28 -> May 06)
            apr_28_close = df_full.loc["2026-04-28", "close"]
            may_06_close = df_full.iloc[-1]["close"]
            current_pct = ((may_06_close / apr_28_close) - 1) * 100
            
            # Evaluation
            status = "ON TRACK" if (pred_signal == "UP" and current_pct > 0) or (pred_signal == "DOWN" and current_pct < 0) else "CONTRARY"
            
            print(f"{symbol:<15} | {pred_signal:<15} | {current_pct:>+19.2f}% | {status}")
            
        except Exception as e:
            print(f"{symbol:<15} | {'Monthly':<15} | ERROR: {str(e)[:40]}")

    print("="*90)

if __name__ == "__main__":
    import asyncio
    asyncio.run(run_monthly_validation())
