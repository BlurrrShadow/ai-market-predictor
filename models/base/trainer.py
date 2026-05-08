import time
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.core.config import get_training_config, get_model_for_timeframe
from app.core.logger import get_logger
from models.base.base_model import BaseModel

logger = get_logger(__name__)


class Trainer:
    """
    Shared training logic for all models.

    Responsibilities:
      - Split data into train / val / test
      - Scale (with 3D support and leakage protection)
      - Call model.train()
      - Evaluate on test set
      - Save model + metadata + scaler
      - Return full training report
    """

    def __init__(self):
        cfg = get_training_config()
        self.test_size       = cfg.get("test_size", 0.2)
        self.validation_size = cfg.get("validation_size", 0.1)
        self.random_state    = cfg.get("random_state", 42)
        self.shuffle         = cfg.get("shuffle", False)   # NEVER shuffle time-series

    # ─── Public API ───────────────────────────────────────────────────────────

    def train(
        self,
        model: BaseModel,
        X: np.ndarray,
        y: np.ndarray,
        scaler_type: str = "robust",
    ) -> dict:
        """
        Full training run:
          1. Split data
          2. Scale (Fitting ONLY on training set to prevent leakage)
          3. Build model
          4. Train
          5. Evaluate
          6. Save model + metadata + scaler
        """
        logger.info(
            f"Training started -> "
            f"model={model.model_name} "
            f"timeframe={model.timeframe} "
            f"samples={len(X)} "
            f"scaler={scaler_type}"
        )

        # ── 1. Split ──────────────────────────────────────────────────────────
        X_train, X_val, X_test, y_train, y_val, y_test = self.split(X, y)

        # ── 1.5 Safety Scrub (Handle Infinity/NaN) ────────────────────────────
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=1e6, neginf=-1e6)
        X_val   = np.nan_to_num(X_val, nan=0.0, posinf=1e6, neginf=-1e6)
        X_test  = np.nan_to_num(X_test, nan=0.0, posinf=1e6, neginf=-1e6)

        # ── 2. Scale (CRITICAL: Fit ONLY on training set) ─────────────────────
        from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
        import joblib
        
        if scaler_type == "robust":
            scaler = RobustScaler()
        elif scaler_type == "standard":
            scaler = StandardScaler()
        elif scaler_type == "minmax":
            scaler = MinMaxScaler()
        else:
            scaler = None
            logger.info("Scaling disabled (scaler_type='none')")

        if scaler:
            # LSTM/Transformer data is 3D (Samples, Seq_Len, Features)
            is_3d = (X_train.ndim == 3)
            if is_3d:
                orig_shape_train = X_train.shape
                orig_shape_val   = X_val.shape
                orig_shape_test  = X_test.shape
                
                X_train = X_train.reshape(-1, orig_shape_train[-1])
                if X_val.size > 0:
                    X_val = X_val.reshape(-1, orig_shape_val[-1])
                if X_test.size > 0:
                    X_test = X_test.reshape(-1, orig_shape_test[-1])

            # Fit ONLY on training data
            X_train = scaler.fit_transform(X_train)
            
            # Transform val and test
            if X_val.size > 0:
                X_val = scaler.transform(X_val)
            if X_test.size > 0:
                X_test = scaler.transform(X_test)
                
            # Reshape back to 3D if needed
            if is_3d:
                X_train = X_train.reshape(orig_shape_train)
                if X_val.size > 0:
                    X_val = X_val.reshape(orig_shape_val)
                if X_test.size > 0:
                    X_test = X_test.reshape(orig_shape_test)

            # Save scaler alongside the model
            scaler_path = model.save_dir / f"{model.model_name}_scaler.joblib"
            joblib.dump(scaler, scaler_path)
            model.metadata["scaler_path"] = str(scaler_path)
            model.metadata["scaler_type"] = scaler_type
        else:
            scaler_path = None

        logger.info(
            f"Data split & scaled -> "
            f"train={len(X_train)} "
            f"val={len(X_val)} "
            f"test={len(X_test)}"
        )

        # ── 3. Build ──────────────────────────────────────────────────────────
        input_size = X_train.shape[-1]
        model.build(input_size=input_size)

        # ── 4. Train ──────────────────────────────────────────────────────────
        start_time    = time.time()
        train_metrics = model.train(X_train, y_train, X_val, y_val)
        train_time    = round(time.time() - start_time, 2)

        logger.info(
            f"Training complete -> "
            f"time={train_time}s "
            f"metrics={train_metrics}"
        )

        # ── 5. Evaluate ───────────────────────────────────────────────────────
        test_metrics = model.evaluate(X_test, y_test)
        logger.info(f"Test evaluation -> {test_metrics}")

        # ── 6. Save ───────────────────────────────────────────────────────────
        model_path = model.save()

        report = {
            "model_name":    model.model_name,
            "timeframe":     model.timeframe,
            "input_size":    X_train.shape[-1],
            "train_samples": len(X_train),
            "val_samples":   len(X_val),
            "test_samples":  len(X_test),
            "train_time_s":  train_time,
            "train_metrics": train_metrics,
            "test_metrics":  test_metrics,
            "model_path":    str(model_path),
            "scaler_path":   str(scaler_path),
        }

        model.metadata.update(report)
        model.save_metadata()

        return report

    def train_from_dataset(
        self,
        model: BaseModel,
        symbol: str,
        timeframe: str,
    ) -> dict:
        """
        Convenience method — loads dataset from disk and trains.
        """
        from data_pipeline.pipeline import DataPipeline

        pipeline = DataPipeline(timeframe=timeframe)
        df = pipeline.load_dataset(symbol)

        if df is None or df.empty:
            raise FileNotFoundError(f"No dataset found for symbol={symbol}")

        X, y = self._extract_X_y(df)
        return self.train(model, X, y)

    def train_global(
        self,
        model: BaseModel,
        timeframe: str,
    ) -> dict:
        """
        Loads ALL datasets and trains a single global model.
        """
        from data_pipeline.pipeline import DataPipeline

        pipeline = DataPipeline(timeframe=timeframe)
        df = pipeline.load_global_dataset()

        if df is None or df.empty:
            raise RuntimeError("Could not build global dataset")

        X, y = self._extract_X_y(df)
        return self.train(model, X, y)

    # ─── Private Helpers ──────────────────────────────────────────────────────

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Splits data into train (70%), val (10%), test (20%).
        Assumes data is already chronological.
        """
        n = len(X)
        test_idx = int(n * (1 - self.test_size))
        val_idx  = int(test_idx * (1 - self.validation_size / (1 - self.test_size)))

        X_train, y_train = X[:val_idx], y[:val_idx]
        X_val,   y_val   = X[val_idx:test_idx], y[val_idx:test_idx]
        X_test,  y_test  = X[test_idx:], y[test_idx:]

        return X_train, X_val, X_test, y_train, y_val, y_test

    def _extract_X_y(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Separates features (X) and target (y) from DataFrame.
        """
        if "target" not in df.columns:
            raise ValueError("Dataset missing 'target' column")

        exclude = ["target", "symbol", "sector_id", "symbol_id", "date"]
        feature_cols = [c for c in df.columns if c not in exclude]

        X = df[feature_cols].values.astype(np.float32)
        y = df["target"].values.astype(np.int64)

        return X, y
