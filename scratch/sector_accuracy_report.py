import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import asyncio

# ── Ensure project root is in path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.model_loader import ModelLoader
from app.services.timeframe_handler import TimeframeHandler
from data_pipeline.fetchers.market_api import MarketDataFetcher
from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures

SECTORS = {
    "Banking": ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "AXISBANK.NS", "KOTAKBANK.NS", "INDUSINDBK.NS", "BANDHANBNK.NS", "IDFCFIRSTB.NS", "YESBANK.NS", "FEDERALBNK.NS"],
    "Energy/Power": ["RELIANCE.NS", "ONGC.NS", "NTPC.NS", "POWERGRID.NS", "COALINDIA.NS", "IOC.NS", "BPCL.NS", "HPCL.NS", "GAIL.NS", "ADANIPOWER.NS", "ADANIENT.NS", "ADANIPORTS.NS", "TATAPOWER.NS"],
    "Metals": ["TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "JINDALSTEL.NS", "NMDC.NS", "SAIL.NS", "VEDL.NS"],
    "Auto": ["TATAMOTORS.NS", "MARUTI.NS", "M&M.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS", "TVSMOTOR.NS", "HEROMOTOCO.NS"],
    "IT": ["TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS", "LTIM.NS", "PERSISTENT.NS", "LTTS.NS"],
    "Pharma": ["SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS", "LUPIN.NS", "BIOCON.NS", "APOLLOHOSP.NS"],
    "Consumption": ["VBL.NS", "COLPAL.NS", "DABUR.NS", "MARICO.NS", "HINDUNILVR.NS", "ITC.NS", "BRITANNIA.NS", "NESTLEIND.NS"],
    "Indices": ["^NSEI", "^BSESN"]
}

async def run_sector_report():
    loader = ModelLoader()
    fetcher = MarketDataFetcher()
    tf_handler = TimeframeHandler()
    tf_feat = TimeframeFeatures()
    
    target_date = "2026-05-04"
    daily_inf_date = "2026-04-30"
    weekly_inf_date = "2026-04-27"
    monthly_inf_date = "2026-04-01"
    
    print(f"\n{'='*110}")
    print(f"  INDUSTRY-WISE ACCURACY REPORT (Simulation: {target_date})")
    print(f"{'='*110}")
    print(f"{'INDUSTRY':<20} | {'DAILY ACC':<12} | {'WEEKLY ACC':<12} | {'MONTHLY ACC':<12} | {'SAMPLES'}")
    print(f"{'-'*110}")

    for sector, symbols in SECTORS.items():
        s_wins_d, s_wins_w, s_wins_m = 0, 0, 0
        s_total = 0
        
        for symbol in symbols:
            try:
                # Fetch data
                df_full = fetcher.fetch(symbol, start_date="2020-01-01", end_date="2026-05-06")
                if df_full is None or len(df_full) < 100: continue
                
                df_full.index = pd.to_datetime(df_full.index)
                available_dates = df_full.index.strftime('%Y-%m-%d').tolist()
                
                if target_date not in available_dates: continue
                target_close = df_full.loc[target_date, "close"]
                if isinstance(target_close, pd.Series): target_close = target_close.iloc[0]
                
                # --- DAILY ---
                model_d, _ = loader.load("today")
                inf_d_dates = [d for d in available_dates if d <= daily_inf_date]
                if not inf_d_dates: continue
                inf_d = inf_d_dates[-1]
                df_d = df_full.loc[:inf_d].copy()
                close_d = df_d.iloc[-1]["close"]
                feat_d = tf_handler._run_feature_pipeline(df_d, symbol, "today")
                feat_d = tf_feat.select_features_for_timeframe(feat_d, "today")
                if "target" in feat_d.columns: feat_d = feat_d.drop(columns=["target"])
                pred_d = "UP" if model_d.predict(feat_d.iloc[-1:].values)[0] == 1 else "DOWN"
                if pred_d == ("UP" if target_close > close_d else "DOWN"): s_wins_d += 1
                
                # --- WEEKLY ---
                model_w, _ = loader.load("weekly")
                inf_w_dates = [d for d in available_dates if d <= weekly_inf_date]
                if not inf_w_dates: continue
                inf_w = inf_w_dates[-1]
                df_w = df_full.loc[:inf_w].copy()
                close_w = df_w.iloc[-1]["close"]
                feat_w = tf_handler._run_feature_pipeline(df_w, symbol, "weekly")
                feat_w = tf_feat.select_features_for_timeframe(feat_w, "weekly")
                if "target" in feat_w.columns: feat_w = feat_w.drop(columns=["target"])
                seq_w = tf_handler._build_sequence(feat_w, "lstm")
                seq_w = np.expand_dims(seq_w, axis=0)
                if hasattr(model_w, "scaler"):
                    s1, s2, s3 = seq_w.shape
                    seq_w = model_w.scaler.transform(seq_w.reshape(-1, s3)).reshape(s1, s2, s3)
                pred_w = "UP" if model_w.predict(seq_w)[0] == 1 else "DOWN"
                if pred_w == ("UP" if target_close > close_w else "DOWN"): s_wins_w += 1
                
                # --- MONTHLY ---
                model_m, _ = loader.load("monthly")
                inf_m_dates = [d for d in available_dates if d <= monthly_inf_date]
                if not inf_m_dates: continue
                inf_m = inf_m_dates[-1]
                df_m = df_full.loc[:inf_m].copy()
                close_m = df_m.iloc[-1]["close"]
                feat_m = tf_handler._run_feature_pipeline(df_m, symbol, "monthly")
                feat_m = tf_feat.select_features_for_timeframe(feat_m, "monthly")
                if "target" in feat_m.columns: feat_m = feat_m.drop(columns=["target"])
                seq_m = tf_handler._build_sequence(feat_m, "lstm")
                seq_m = np.expand_dims(seq_m, axis=0)
                if hasattr(model_m, "scaler"):
                    s1, s2, s3 = seq_m.shape
                    seq_m = model_m.scaler.transform(seq_m.reshape(-1, s3)).reshape(s1, s2, s3)
                pred_m = "UP" if model_m.predict(seq_m)[0] == 1 else "DOWN"
                if pred_m == ("UP" if target_close > close_m else "DOWN"): s_wins_m += 1
                
                s_total += 1
            except Exception as e:
                continue
                
        if s_total > 0:
            acc_d = (s_wins_d / s_total) * 100
            acc_w = (s_wins_w / s_total) * 100
            acc_m = (s_wins_m / s_total) * 100
            print(f"{sector:<20} | {acc_d:>10.2f}% | {acc_w:>10.2f}% | {acc_m:>10.2f}% | {s_total}")

    print(f"{'='*110}\n")

if __name__ == "__main__":
    asyncio.run(run_sector_report())
