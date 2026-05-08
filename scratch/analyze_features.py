import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ".")))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "ai-market-predictor")))

from data_pipeline.pipeline import DataPipeline
from app.core.config import get_market_config
from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures

def analyze_features(timeframe="today"):
    print(f"--- Analyzing Features for {timeframe} ---")
    
    # 1. Load Data
    pipeline = DataPipeline()
    symbols = get_market_config()["symbols"]
    
    print(f"Loading global dataset for {timeframe}...")
    # We'll build the global dataset for analysis
    all_dfs = []
    for symbol in symbols:
        path = Path(f"ai-market-predictor/data/datasets/{symbol}_{timeframe}.csv")
        if path.exists():
            df = pd.read_csv(path)
            all_dfs.append(df)
    
    if not all_dfs:
        print("No datasets found. Run pipeline first.")
        return

    df = pd.concat(all_dfs, ignore_index=True)
    
    # Clean up features for analysis (exclude target and metadata)
    tf_handler = TimeframeFeatures()
    df_features = tf_handler.select_features_for_timeframe(df, timeframe)
    
    # Select only numeric columns for correlation/importance
    df_features = df_features.select_dtypes(include=[np.number])
    
    # Drop target if present for correlation analysis
    target_col = "target"
    if target_col in df_features.columns:
        y = df_features[target_col]
        df_features = df_features.drop(columns=[target_col])
    else:
        y = None

    print(f"Total features to analyze: {len(df_features.columns)}")

    # 2. Correlation Analysis
    print("\n[1] Checking for Highly Correlated (Redundant) Features...")
    corr_matrix = df_features.corr().abs()
    
    # Select upper triangle of correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    # Find features with correlation greater than 0.95
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
    
    print(f"Found {len(to_drop)} features with > 0.95 correlation:")
    for col in to_drop:
        # Find which feature it's correlated with
        correlated_with = upper.index[upper[col] > 0.95].tolist()
        print(f"  - {col} (Correlated with: {correlated_with})")

    # 3. Feature Importance (using XGBoost)
    print("\n[2] Checking Feature Importance (XGBoost)...")
    from xgboost import XGBClassifier
    
    # Prepare data
    X = df_features.values
    if y is None:
        print("Target column missing, skipping importance analysis.")
    else:
        # Safety scrub for Inf/NaN
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        model = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
        model.fit(X, y)
        
        importances = pd.Series(model.feature_importances_, index=df_features.columns).sort_values(ascending=False)
        
        print("\nTop 40 Most Important Features:")
        print(importances.head(40))
        
        print("\nBottom 10 (Garbage Candidates):")
        bottom = importances.tail(10)
        print(bottom)
        
        zero_imp = importances[importances == 0]
        print(f"\nFound {len(zero_imp)} features with EXACTLY zero importance.")
        if not zero_imp.empty:
            print(zero_imp.index.tolist())

    # 4. Summary Recommendation
    print("\n--- Summary Recommendations ---")
    redundant = set(to_drop)
    garbage = set(importances[importances < 0.001].index) if y is not None else set()
    
    total_to_remove = redundant.union(garbage)
    print(f"Suggested for removal: {len(total_to_remove)} features")
    print(f"Expected new feature count: {len(df_features.columns) - len(total_to_remove)}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeframe", type=str, default="today")
    args = parser.parse_args()
    
    analyze_features(args.timeframe)
