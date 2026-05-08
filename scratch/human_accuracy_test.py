import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import torch
import asyncio

# ── Ensure project root is in path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.model_loader import ModelLoader
from app.services.timeframe_handler import TimeframeHandler
from data_pipeline.fetchers.market_api import MarketDataFetcher
from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures
from app.core.config import get_symbols
from app.core.logger import get_logger

logger = get_logger(__name__)

async def run_human_accuracy_test():
    symbols = get_symbols()
    # Filter to first 50 to avoid hitting rate limits or taking too long
    # symbols = symbols[:50] 
    
    loader = ModelLoader()
    fetcher = MarketDataFetcher()
    tf_handler = TimeframeHandler()
    tf_feat = TimeframeFeatures()
    
    # Dates (Adjusted for data availability)
    target_date = "2026-05-04" 
    daily_inf_date = "2026-04-30"
    weekly_inf_date = "2026-04-27"
    monthly_inf_date = "2026-04-01"
    
    results = []

    print(f"\n{'='*110}")
    print(f"  HUMAN ACCURACY TEST - Simulation for {target_date}")
    print(f"{'='*110}")
    print(f"{'SYMBOL':<15} | {'DAILY':<10} | {'WEEKLY':<10} | {'MONTHLY':<10} | {'WINS':<5} | {'LOSSES':<5} | {'WIN %'}")
    print(f"{'-'*110}")

    for symbol in symbols:
        try:
            # Fetch data (from 2020 to get enough history for all indicators)
            df_full = fetcher.fetch(symbol, start_date="2020-01-01", end_date="2026-05-06")
            if df_full is None or len(df_full) < 100: continue
            
            # Ensure DatetimeIndex
            df_full.index = pd.to_datetime(df_full.index)
            available_dates = df_full.index.strftime('%Y-%m-%d').tolist()
            
            # Actual Target Close
            if target_date not in available_dates: continue
            target_close = df_full.loc[target_date, "close"]
            if isinstance(target_close, pd.Series): target_close = target_close.iloc[0]
            
            # --- 1. DAILY ---
            model_d, _ = loader.load("today")
            # Slice up to daily_inf_date
            inf_dates = [d for d in available_dates if d <= daily_inf_date]
            if not inf_dates: continue
            last_inf_date = inf_dates[-1]
            df_d = df_full.loc[:last_inf_date].copy()
            close_d = df_d.iloc[-1]["close"]
            
            feat_d = tf_handler._run_feature_pipeline(df_d, symbol, "today")
            # --- 1. DAILY ---
            model_d, _ = loader.load("today")
            # Slice up to daily_inf_date
            inf_dates = [d for d in available_dates if d <= daily_inf_date]
            if not inf_dates: continue
            last_inf_date = inf_dates[-1]
            df_d = df_full.loc[:last_inf_date].copy()
            close_d = df_d.iloc[-1]["close"]
            
            feat_d = tf_handler._run_feature_pipeline(df_d, symbol, "today")
            feat_d = tf_feat.select_features_for_timeframe(feat_d, "today")
            if "target" in feat_d.columns: feat_d = feat_d.drop(columns=["target"])
            
            pred_indices_d = model_d.predict(feat_d.iloc[-1:].values)
            pred_idx_d = pred_indices_d[0]
            pred_d = "UP" if pred_idx_d == 1 else "DOWN"
            act_d = "UP" if target_close > close_d else "DOWN"
            win_d = 1 if pred_d == act_d else 0
            
            # --- 2. WEEKLY ---
            model_w, _ = loader.load("weekly")
            inf_dates_w = [d for d in available_dates if d <= weekly_inf_date]
            if not inf_dates_w: continue
            last_inf_w = inf_dates_w[-1]
            df_w = df_full.loc[:last_inf_w].copy()
            close_w = df_w.iloc[-1]["close"]
            
            feat_w = tf_handler._run_feature_pipeline(df_w, symbol, "weekly")
            feat_w = tf_feat.select_features_for_timeframe(feat_w, "weekly")
            if "target" in feat_w.columns: feat_w = feat_w.drop(columns=["target"])
            
            seq_w = tf_handler._build_sequence(feat_w, "lstm")
            seq_w = np.expand_dims(seq_w, axis=0)
            if hasattr(model_w, "scaler"):
                s1, s2, s3 = seq_w.shape
                seq_w = model_w.scaler.transform(seq_w.reshape(-1, s3)).reshape(s1, s2, s3)
            pred_idx_w = model_w.predict(seq_w)[0]
            pred_w = "UP" if pred_idx_w == 1 else "DOWN"
            act_w = "UP" if target_close > close_w else "DOWN"
            win_w = 1 if pred_w == act_w else 0
            
            # --- 3. MONTHLY ---
            model_m, _ = loader.load("monthly")
            inf_dates_m = [d for d in available_dates if d <= monthly_inf_date]
            if not inf_dates_m: continue
            last_inf_m = inf_dates_m[-1]
            df_m = df_full.loc[:last_inf_m].copy()
            close_m = df_m.iloc[-1]["close"]
            
            feat_m = tf_handler._run_feature_pipeline(df_m, symbol, "monthly")
            feat_m = tf_feat.select_features_for_timeframe(feat_m, "monthly")
            if "target" in feat_m.columns: feat_m = feat_m.drop(columns=["target"])
            
            seq_m = tf_handler._build_sequence(feat_m, "lstm")
            seq_m = np.expand_dims(seq_m, axis=0)
            if hasattr(model_m, "scaler"):
                s1, s2, s3 = seq_m.shape
                seq_m = model_m.scaler.transform(seq_m.reshape(-1, s3)).reshape(s1, s2, s3)
            pred_idx_m = model_m.predict(seq_m)[0]
            pred_m = "UP" if pred_idx_m == 1 else "DOWN"
            act_m = "UP" if target_close > close_m else "DOWN"
            win_m = 1 if pred_m == act_m else 0
            
            total_wins = win_d + win_w + win_m
            total_losses = 3 - total_wins
            win_pct = (total_wins / 3) * 100
            
            results.append({
                "symbol": symbol,
                "win_d": win_d, "win_w": win_w, "win_m": win_m,
                "total_wins": total_wins, "total_losses": total_losses
            })
            print(f"{symbol:<15} | {pred_d:<10} | {pred_w:<10} | {pred_m:<10} | {total_wins:<5} | {total_losses:<5} | {win_pct:.1f}%")
            
        except Exception as e:
            print(f"{symbol:<15} | ERROR: {str(e)}")

    # --- FINAL AGGREGATE ---
    if not results: return
    
    total_d = sum(r["win_d"] for r in results)
    total_w = sum(r["win_w"] for r in results)
    total_m = sum(r["win_m"] for r in results)
    total_samples = len(results)
    
    print(f"\n{'='*110}")
    print(f"  FINAL PROBABILITY TABLE")
    print(f"{'-'*110}")
    print(f"  Timeframe | Total Trades | Wins | Losses | Probability")
    print(f"{'-'*110}")
    print(f"  Daily     | {total_samples:<12} | {total_d:<4} | {total_samples-total_d:<6} | {(total_d/total_samples)*100:.2f}%")
    print(f"  Weekly    | {total_samples:<12} | {total_w:<4} | {total_samples-total_w:<6} | {(total_w/total_samples)*100:.2f}%")
    print(f"  Monthly   | {total_samples:<12} | {total_m:<4} | {total_samples-total_m:<6} | {(total_m/total_samples)*100:.2f}%")
    
    # Universal Indicator
    total_wins_all = total_d + total_w + total_m
    total_trades_all = total_samples * 3
    universal_prob = (total_wins_all / total_trades_all) * 100
    
    print(f"\n  UNIVERSAL AGGREGATED PROBABILITY: {universal_prob:.2f}%")
    print(f"  TOTAL P/L SUMMARY: {total_wins_all} Wins / {total_trades_all - total_wins_all} Losses")
    print(f"{'='*110}\n")

if __name__ == "__main__":
    asyncio.run(run_human_accuracy_test())
