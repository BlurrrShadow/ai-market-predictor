import argparse
import sys
from pathlib import Path
from typing import Optional

# ── Ensure project root is in path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from app.core.config import get_model_for_timeframe
from app.core.constants import (
    TIMEFRAMES,
    MODEL_XGBOOST,
    MODEL_LSTM,
    MODEL_TRANSFORMER,
    MODEL_ENSEMBLE,
)
from app.core.logger import get_logger
from models.base.trainer import Trainer

logger = get_logger(__name__)


def get_model(model_name: str, timeframe: str):
    """Factory — returns correct model instance for given name."""
    if model_name == MODEL_XGBOOST:
        from models.architectures.xgboost_model import XGBoostModel
        return XGBoostModel(timeframe=timeframe)

    elif model_name == MODEL_LSTM:
        from models.architectures.lstm_model import LSTMModel
        return LSTMModel(timeframe=timeframe)

    elif model_name == MODEL_TRANSFORMER:
        from models.architectures.transformer_model import TransformerModel
        return TransformerModel(timeframe=timeframe)

    elif model_name == MODEL_ENSEMBLE:
        from models.architectures.ensemble_model import EnsembleModel
        return EnsembleModel(timeframe=timeframe)

    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_for_timeframe(
    timeframe:  str,
    symbol:     str = None,
    model_name: Optional[str] = None,
    is_shadow:  bool = False,
    scaler_type: str = "robust",
) -> dict:
    """
    Full training run for a given timeframe.
    """
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Invalid timeframe: {timeframe}")

    # ── Resolve model ─────────────────────────────────────────────────────────
    resolved_model = model_name or get_model_for_timeframe(timeframe)

    # ── Load dataset ──────────────────────────────────────────────────────────
    from data_pipeline.pipeline import DataPipeline
    pipeline = DataPipeline(timeframe=timeframe)

    if symbol:
        df = pipeline.load_dataset(symbol)
    else:
        df = pipeline.load_global_dataset()

    if df is None or df.empty:
        raise FileNotFoundError(f"No dataset found for {timeframe}")

    logger.info(f"Dataset loaded -> rows={len(df)} cols={len(df.columns)}")

    # ── Prune Features for Timeframe (Garbage Removal) ────────────────────────
    from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures
    tf_features = TimeframeFeatures()
    
    # Save symbol for grouping before it gets dropped
    symbols_col = df["symbol"] if "symbol" in df.columns else None
    
    # Prune
    df = tf_features.select_features_for_timeframe(df, timeframe)
    
    # Re-attach symbol for grouping if it was there
    if symbols_col is not None:
        df["symbol"] = symbols_col

    logger.info(f"Dataset pruned for {timeframe} -> features={len(df.columns) - 1}") # -1 for target/symbol

    # ── Extract / Build Sequences ─────────────────────────────────────────────
    trainer = Trainer()
    
    if resolved_model in (MODEL_LSTM, MODEL_TRANSFORMER):
        from app.core.config import get_model_params

        params      = get_model_params(resolved_model)
        seq_len     = params.get("sequence_length", 60)
        
        # CRITICAL: Build sequences PER SYMBOL so we don't mix stocks in sequences
        X_all, y_all, dates_all = [], [], []
        
        if "symbol" in df.columns:
            logger.info("Building sequences for Global dataset (per-symbol)...")
            
            for sym, group in df.groupby("symbol"):
                # Sort group by date just in case
                group = group.sort_index()
                # Drop symbol before building sequences to ensure correct input_size
                group_features = group.drop(columns=["symbol"])
                
                X_sym, y_sym, dates_sym = tf_features.build_sequences(
                    group_features, 
                    sequence_length=seq_len,
                    include_dates=True
                )
                if len(X_sym) > 0:
                    X_all.append(X_sym)
                    y_all.append(y_sym)
                    dates_all.append(dates_sym)
            
            X = np.concatenate(X_all, axis=0)
            y = np.concatenate(y_all, axis=0)
            dates = np.concatenate(dates_all, axis=0)
            
            # ── CRITICAL FIX: Sort ALL sequences chronologically ──────────────
            # This ensures that the last 20% (Test Set) contains the LATEST
            # data from ALL symbols, rather than just the last few symbols.
            sort_idx = np.argsort(dates)
            X = X[sort_idx]
            y = y[sort_idx]
            
            logger.info(f"Global sequences sorted chronologically -> first={dates.min()} last={dates.max()}")
            
        else:
            X, y, _ = tf_features.build_sequences(df, sequence_length=seq_len)

        logger.info(f"Sequences built -> X={X.shape} y={y.shape}")
    else:
        # Standard flat features (XGBoost)
        # Drop symbol if it was re-attached
        if "symbol" in df.columns:
            df = df.drop(columns=["symbol"])
            
        y = df["target"].values
        X = df.drop(columns=["target"]).values
        logger.info(f"Flat features built -> X={X.shape} y={y.shape}")

    # ── Instantiate + train model ─────────────────────────────────────────────
    model = get_model(resolved_model, timeframe)
    
    if is_shadow:
        model.model_name = f"{model.model_name}_shadow"

    report = trainer.train(model, X, y, scaler_type=scaler_type)
    
    # ── Shadow Promotion ──────────────────────────────────────────────────────
    if is_shadow:
        # Promotion logic would go here
        pass

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train market predictor model")
    parser.add_argument("--symbol", type=str, default=None)
    parser.add_argument("--timeframe", type=str, required=True, choices=TIMEFRAMES)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--global", dest="global_mode", action="store_true")
    parser.add_argument("--shadow", action="store_true")
    parser.add_argument("--scaler", type=str, default="robust", choices=["robust", "standard", "minmax", "none"])
    parser.add_argument("--multi-scale", action="store_true", help="Try multiple scalers and report best")

    args = parser.parse_args()
    symbol = None if args.global_mode else args.symbol

    if args.multi_scale:
        logger.info("Starting Multi-Scale Training Sequence...")
        scalers = ["robust", "standard", "minmax"]
        results = {}
        for s in scalers:
            try:
                report = train_for_timeframe(
                    timeframe  = args.timeframe,
                    symbol     = symbol,
                    model_name = args.model,
                    is_shadow  = args.shadow,
                    scaler_type = s
                )
                results[s] = report["test_metrics"]["accuracy"]
                print(f"Scaler: {s} -> Accuracy: {report['test_metrics']['accuracy']:.4f}")
            except Exception as e:
                logger.error(f"Failed training with scaler {s}: {e}")
        
        best_scaler = max(results, key=results.get)
        print(f"\nBest Scaler for {args.timeframe}: {best_scaler} (Acc: {results[best_scaler]:.4f})")
    else:
        report = train_for_timeframe(
            timeframe  = args.timeframe,
            symbol     = symbol,
            model_name = args.model,
            is_shadow  = args.shadow,
            scaler_type = args.scaler
        )
        print(f"\nFinal Report ({args.scaler} scaler):\nAccuracy: {report['test_metrics']['accuracy']:.4f}\nAUC: {report['test_metrics']['auc']:.4f}")
