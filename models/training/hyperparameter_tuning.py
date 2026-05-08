import json
from typing import Any, Optional

import numpy as np
from sklearn.model_selection import ParameterGrid

from app.core.constants import (
    MODEL_XGBOOST,
    MODEL_LSTM,
    TIMEFRAMES,
    MODELS_DIR,
)
from app.core.logger import get_logger
from models.base.trainer import Trainer

logger = get_logger(__name__)


class HyperparameterTuner:
    """
    Grid search hyperparameter tuning for XGBoost and LSTM models.

    Strategy:
      - For XGBoost: full sklearn-style grid search on param grid
      - For LSTM:    lightweight grid search on key params (lr, hidden_size)
      - Uses validation AUC as the selection metric
      - Saves best params to models/saved/{timeframe}/{model}_best_params.json
    """

    XGBOOST_GRID = {
        "n_estimators":    [200, 300, 500],
        "max_depth":       [4, 6, 8],
        "learning_rate":   [0.01, 0.05, 0.1],
        "subsample":       [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
    }

    LSTM_GRID = {
        "hidden_size":   [64, 128, 256],
        "num_layers":    [1, 2, 3],
        "dropout":       [0.1, 0.2, 0.3],
        "learning_rate": [0.0005, 0.001, 0.005],
    }

    def __init__(self, timeframe: str):
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"Invalid timeframe: {timeframe}")
        self.timeframe = timeframe
        self.trainer   = Trainer()

    # ─── Public API ───────────────────────────────────────────────────────────

    def tune_xgboost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Optional[dict] = None,
        max_combinations: int = 20,
    ) -> dict:
        """
        Grid search for XGBoost.
        Returns best params + full search results.
        """
        grid   = list(ParameterGrid(param_grid or self.XGBOOST_GRID))
        grid   = grid[:max_combinations]     # cap for speed

        logger.info(
            f"XGBoost tuning -> "
            f"timeframe={self.timeframe} "
            f"combinations={len(grid)}"
        )

        results = self._search(
            model_name = MODEL_XGBOOST,
            X          = X,
            y          = y,
            param_grid = grid,
        )

        return self._finalize(MODEL_XGBOOST, results)

    def tune_lstm(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Optional[dict] = None,
        max_combinations: int = 10,
    ) -> dict:
        """
        Grid search for LSTM (lightweight — fewer combos due to training cost).
        Returns best params + full search results.
        """
        grid = list(ParameterGrid(param_grid or self.LSTM_GRID))
        grid = grid[:max_combinations]

        logger.info(
            f"LSTM tuning -> "
            f"timeframe={self.timeframe} "
            f"combinations={len(grid)}"
        )

        results = self._search(
            model_name = MODEL_LSTM,
            X          = X,
            y          = y,
            param_grid = grid,
        )

        return self._finalize(MODEL_LSTM, results)

    def load_best_params(self, model_name: str) -> dict:
        """Load previously saved best params from disk."""
        path = MODELS_DIR / self.timeframe / f"{model_name}_best_params.json"
        if not path.exists():
            logger.warning(f"No best params found at {path}")
            return {}
        with open(path) as f:
            return json.load(f)

    # ─── Private ──────────────────────────────────────────────────────────────

    def _search(
        self,
        model_name: str,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: list[dict],
    ) -> list[dict]:
        """Run grid search. Returns list of result dicts sorted by val AUC."""
        from models.training.train import get_model

        X_train, X_val, X_test, y_train, y_val, y_test = self.trainer.split(X, y)
        results = []

        for i, params in enumerate(param_grid):
            logger.info(f"Combo {i+1}/{len(param_grid)} -> {params}")

            try:
                model = get_model(model_name, self.timeframe)
                self._apply_params(model, params)
                model.build()
                model.train(X_train, y_train, X_val, y_val)
                metrics = model.evaluate(X_val, y_val)

                results.append({
                    "params":   params,
                    "val_auc":  metrics["auc"],
                    "val_acc":  metrics["accuracy"],
                    "val_f1":   metrics["f1"],
                })

                logger.info(
                    f"Combo {i+1} -> "
                    f"auc={metrics['auc']} "
                    f"acc={metrics['accuracy']}"
                )

            except Exception as e:
                logger.warning(f"Combo {i+1} failed: {e}")
