import numpy as np
from pathlib import Path
from typing import Optional

from app.core.config import get_model_params
from app.core.constants import MODEL_ENSEMBLE, MODEL_XGBOOST, MODEL_LSTM
from app.core.logger import get_logger
from models.base.base_model import BaseModel

logger = get_logger(__name__)


class EnsembleModel(BaseModel):
    """
    Weighted ensemble that combines XGBoost + LSTM predictions.

    Strategy:
      - Each model predicts P(UP) independently
      - Final probability = weighted average of both
      - Weights are configurable in model_config.yaml

    Both sub-models must be trained and saved before ensemble can run.
    """

    def __init__(self, timeframe: str):
        super().__init__(model_name=MODEL_ENSEMBLE, timeframe=timeframe)
        self.params  = get_model_params(MODEL_ENSEMBLE)
        self.models  = {}       # {"xgboost": XGBoostModel, "lstm": LSTMModel}
        self.weights = {}       # {"xgboost": 0.5, "lstm": 0.5}

    # ─── Interface Implementation ─────────────────────────────────────────────

    def build(self, **kwargs) -> None:
        """Instantiate and load all sub-models."""
        from models.architectures.xgboost_model import XGBoostModel
        from models.architectures.lstm_model import LSTMModel

        model_names = self.params.get("models", [MODEL_XGBOOST, MODEL_LSTM])
        raw_weights = self.params.get("weights", [0.5, 0.5])

        # Normalize weights to sum to 1
        total = sum(raw_weights)
        norm_weights = [w / total for w in raw_weights]

        model_map = {
            MODEL_XGBOOST: XGBoostModel,
            MODEL_LSTM:    LSTMModel,
        }

        for name, weight in zip(model_names, norm_weights):
            if name not in model_map:
                raise ValueError(f"Unsupported ensemble member: {name}")

            model_cls        = model_map[name]
            model            = model_cls(timeframe=self.timeframe)
            model.build()
            model.load()                   # load pre-trained weights

            self.models[name]  = model
            self.weights[name] = weight
            logger.info(f"Ensemble member loaded -> {name} weight={weight:.2f}")

        logger.info(
            f"Ensemble built -> "
            f"members={list(self.models.keys())} "
            f"weights={self.weights}"
        )

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Ensemble does not train from scratch.
        Sub-models must be individually trained first.
        This method just validates all members are loaded.
        """
        if not self.models:
            raise RuntimeError(
                "Ensemble has no sub-models. Call build() first, "
                "and ensure sub-models are trained and saved."
            )

        self.is_trained = True
        metrics = {
            "members":  list(self.models.keys()),
            "weights":  self.weights,
            "note":     "Ensemble uses pre-trained sub-models",
        }

        logger.info(f"Ensemble ready -> {metrics}")
        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns class prediction (0=DOWN, 1=UP) from weighted ensemble."""
        self._check_trained()
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Returns weighted average probability from all sub-models.
        Shape: (n_samples, 2) -> [P(DOWN), P(UP)]
        """
        self._check_trained()

        weighted_proba = None

        for name, model in self.models.items():
            weight = self.weights[name]
            proba  = model.predict_proba(X)         # (n_samples, 2)

            if weighted_proba is None:
                weighted_proba = weight * proba
            else:
                weighted_proba += weight * proba

        return weighted_proba

    def save(self) -> Path:
        """
        Ensemble itself has no weights to save —
        sub-models are saved independently.
        Saves metadata only.
        """
        path = self.save_metadata(extra={
            "members": list(self.models.keys()),
            "weights": self.weights,
        })
        logger.info(f"Ensemble metadata saved -> {path}")
        return path

    def load(self) -> None:
        """Load ensemble by calling build() which loads all sub-models."""
        self.build()
        self.is_trained = True

    # ─── Ensemble Specific ────────────────────────────────────────────────────

    def update_weights(self, weights: dict) -> None:
        """
        Dynamically update ensemble weights.
        weights: {"xgboost": 0.6, "lstm": 0.4}
        """
        total = sum(weights.values())
        self.weights = {k: v / total for k, v in weights.items()}
        logger.info(f"Ensemble weights updated -> {self.weights}")

    def member_predictions(self, X: np.ndarray) -> dict:
        """
        Returns individual predictions from each sub-model.
        Useful for debugging and analysis.
        """
        self._check_trained()
        results = {}
        for name, model in self.models.items():
            proba         = model.predict_proba(X)
            results[name] = {
                "prob_up":   float(proba[:, 1].mean()),
                "prob_down": float(proba[:, 0].mean()),
                "weight":    self.weights[name],
            }
        return results

    # ─── Private ──────────────────────────────────────────────────────────────

    def _check_trained(self):
        if not self.is_trained or not self.models:
            raise RuntimeError(
                "Ensemble model is not ready. "
                "Call build() to load sub-models first."
            )
