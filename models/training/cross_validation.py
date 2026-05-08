from typing import Optional

import numpy as np
import pandas as pd

from app.core.constants import TIMEFRAMES, MODEL_XGBOOST, MODEL_LSTM
from app.core.logger import get_logger

logger = get_logger(__name__)


class TimeSeriesCrossValidator:
    """
    Walk-forward cross-validation for time-series market data.

    Standard k-fold CV is WRONG for time-series —
    it leaks future data into training. Walk-forward
    ensures training always uses only past data.

    Strategy: Expanding window
      Fold 1: train[0:split1]  -> val[split1:split2]
      Fold 2: train[0:split2]  -> val[split2:split3]
      Fold 3: train[0:split3]  -> val[split3:split4]
      ...
    """

    def __init__(
        self,
        n_splits:      int = 5,
        min_train_size: float = 0.5,     # minimum 50% of data for first fold
    ):
        self.n_splits       = n_splits
        self.min_train_size = min_train_size

    # ─── Public API ───────────────────────────────────────────────────────────

    def validate(
        self,
        model_name:  str,
        timeframe:   str,
        X:           np.ndarray,
        y:           np.ndarray,
    ) -> dict:
        """
        Run walk-forward cross-validation.

        Returns:
            {
              "mean_accuracy": 0.62,
              "mean_auc":      0.68,
              "mean_f1":       0.61,
              "std_auc":       0.03,
              "fold_results":  [...],
            }
        """
        logger.info(
            f"Walk-forward CV -> "
            f"model={model_name} "
            f"timeframe={timeframe} "
            f"n_splits={self.n_splits} "
            f"samples={len(X)}"
        )

        splits       = list(self._generate_splits(len(X)))
        fold_results = []

        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            logger.info(
                f"Fold {fold_idx+1}/{self.n_splits} -> "
                f"train={len(train_idx)} val={len(val_idx)}"
            )

            try:
                metrics = self._run_fold(
                    model_name = model_name,
                    timeframe  = timeframe,
                    X_train    = X[train_idx],
                    y_train    = y[train_idx],
                    X_val      = X[val_idx],
                    y_val      = y[val_idx],
                )
                fold_results.append({
                    "fold":     fold_idx + 1,
                    "train_n":  len(train_idx),
                    "val_n":    len(val_idx),
                    **metrics,
                })
                logger.info(
                    f"Fold {fold_idx+1} -> "
                    f"acc={metrics['accuracy']} "
                    f"auc={metrics['auc']} "
                    f"f1={metrics['f1']}"
                )

            except Exception as e:
                logger.error(f"Fold {fold_idx+1} failed: {e}", exc_info=True)
                fold_results.append({
                    "fold":  fold_idx + 1,
                    "error": str(e),
                })

        return self._aggregate(fold_results)

    def validate_from_dataset(
        self,
        model_name: str,
        timeframe:  str,
        symbol:     str,
    ) -> dict:
        """Convenience — loads dataset from disk and runs CV."""
        from data_pipeline.pipeline import DataPipeline
        from models.base.trainer import Trainer

        pipeline = DataPipeline(timeframe=timeframe)
        df       = pipeline.load_dataset(symbol)

        if df is None or df.empty:
            raise FileNotFoundError(
                f"No dataset for symbol={symbol} timeframe={timeframe}"
            )

        trainer = Trainer()
        X, y    = trainer._extract_X_y(df)

        # Build sequences for LSTM
        if model_name == MODEL_LSTM:
            from data_pipeline.feature_engineering.timeframe_features import TimeframeFeatures
            from app.core.config import get_model_params

            params  = get_model_params(model_name)
            seq_len = params.get("sequence_length", 60)
            tf      = TimeframeFeatures()
            X, y    = tf.build_sequences(df, sequence_length=seq_len)

        return self.validate(model_name, timeframe, X, y)

    def split_summary(self, n_samples: int) -> pd.DataFrame:
        """
        Returns a DataFrame showing the train/val split for each fold.
        Useful for visualizing the CV strategy before running it.
        """
        rows = []
        for i, (train_idx, val_idx) in enumerate(self._generate_splits(n_samples)):
            rows.append({
                "fold":         i + 1,
                "train_start":  train_idx[0],
                "train_end":    train_idx[-1],
                "val_start":    val_idx[0],
                "val_end":      val_idx[-1],
                "train_size":   len(train_idx),
                "val_size":     len(val_idx),
            })
        return pd.DataFrame(rows)

    # ─── Private ──────────────────────────────────────────────────────────────

    def _generate_splits(self, n: int):
        """
        Yields (train_indices, val_indices) for each fold.
        Expanding window — train grows with each fold.
        """
        min_train = int(n * self.min_train_size)
        remaining = n - min_train
        fold_size = remaining // self.n_splits

        if fold_size < 10:
            raise ValueError(
                f"Not enough data for {self.n_splits} folds. "
                f"Reduce n_splits or get more data."
            )

        for i in range(self.n_splits):
            train_end = min_train + i * fold_size
            val_end   = train_end + fold_size

            train_idx = np.arange(0, train_end)
            val_idx   = np.arange(train_end, val_end)

            yield train_idx, val_idx

    def _run_fold(
        self,
        model_name: str,
        timeframe:  str,
        X_train:    np.ndarray,
        y_train:    np.ndarray,
        X_val:      np.ndarray,
        y_val:      np.ndarray,
    ) -> dict:
        """Train + evaluate model on a single fold."""
        from models.training.train import get_model

        model = get_model(model_name, timeframe)

        if model_name in (MODEL_LSTM,):
            input_size = X_train.shape[-1]
            model.build(input_size=input_size)
        else:
            model.build()

        model.train(X_train, y_train, X_val, y_val)
        return model.evaluate(X_val, y_val)

    def _aggregate(self, fold_results: list) -> dict:
        """Compute mean + std metrics across all folds."""
        valid = [f for f in fold_results if "error" not in f]

        if not valid:
            raise RuntimeError("All CV folds failed.")

        metrics_keys = ["accuracy", "precision", "recall", "f1", "auc"]
        aggregated   = {"fold_results": fold_results}

        for key in metrics_keys:
            values = [f[key] for f in valid if key in f]
            if values:
                aggregated[f"mean_{key}"] = round(float(np.mean(values)), 4)
                aggregated[f"std_{key}"]  = round(float(np.std(values)), 4)

        aggregated["n_folds"]       = self.n_splits
        aggregated["valid_folds"]   = len(valid)
        aggregated["failed_folds"]  = len(fold_results) - len(valid)

        logger.info(
            f"CV complete -> "
            f"mean_auc={aggregated.get('mean_auc')} "
            f"std_auc={aggregated.get('std_auc')} "
            f"mean_acc={aggregated.get('mean_accuracy')}"
        )

        return aggregated
