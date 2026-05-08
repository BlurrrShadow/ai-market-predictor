import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.core.constants import MODELS_DIR, MODELS_V2_DIR
from app.core.logger import get_logger

logger = get_logger(__name__)


class BaseModel(ABC):
    """
    Abstract base class for all ML models.
    Every model (XGBoost, LSTM, Transformer, Ensemble) must extend this.

    Enforces a consistent interface:
      - train(X, y)
      - predict(X)
      - predict_proba(X)
      - save(timeframe)
      - load(timeframe)
      - evaluate(X, y)
    """

    def __init__(self, model_name: str, timeframe: str, version: str = "v2"):
        self.model_name  = model_name
        self.timeframe   = timeframe
        self.model       = None          # actual model object set by subclass
        self.is_trained  = False
        self.metadata    = {}            # stores training info, metrics etc.
        
        # Use versioned directory (default v2)
        base_dir = MODELS_V2_DIR if version == "v2" else MODELS_DIR
        self.save_dir = base_dir / timeframe
        self.save_dir.mkdir(parents=True, exist_ok=True)

    # ─── Abstract Interface ───────────────────────────────────────────────────

    @abstractmethod
    def build(self, **kwargs) -> None:
        """Initialize model architecture. Called before train()."""
        ...

    @abstractmethod
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Train the model.
        Returns dict of training metrics e.g. {"loss": 0.3, "accuracy": 0.82}
        """
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns class predictions (0 or 1)."""
        ...

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Returns probability array of shape (n_samples, 2).
        Column 0 = P(DOWN), Column 1 = P(UP)
        """
        ...

    @abstractmethod
    def save(self) -> Path:
        """Persist model to disk. Returns saved file path."""
        ...

    @abstractmethod
    def load(self) -> None:
        """Load model from disk into self.model."""
        ...

    # ─── Shared Concrete Methods ──────────────────────────────────────────────

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> dict:
        """
        Evaluate model on given data.
        Returns accuracy, precision, recall, f1, auc metrics.
        """
        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
            roc_auc_score,
            confusion_matrix,
        )

        if not self.is_trained:
            raise RuntimeError("Model must be trained before evaluation")

        preds = self.predict(X)
        proba = self.predict_proba(X)[:, 1]    # P(UP)

        metrics = {
            "accuracy":         round(float(accuracy_score(y, preds)), 4),
            "precision":        round(float(precision_score(y, preds, zero_division=0)), 4),
            "recall":           round(float(recall_score(y, preds, zero_division=0)), 4),
            "f1":               round(float(f1_score(y, preds, zero_division=0)), 4),
            "auc":              round(float(roc_auc_score(y, proba)), 4),
            "confusion_matrix": confusion_matrix(y, preds).tolist(),
        }

        logger.info(
            f"Evaluation -> model={self.model_name} timeframe={self.timeframe} "
            f"accuracy={metrics['accuracy']} auc={metrics['auc']}"
        )
        return metrics

    def save_metadata(self, extra: dict = None) -> Path:
        """
        Save model metadata (metrics, config, training info) as JSON.
        Saved alongside the model file.
        """
        meta = {
            "model_name":  self.model_name,
            "timeframe":   self.timeframe,
            "is_trained":  self.is_trained,
            **self.metadata,
        }
        if extra:
            meta.update(extra)

        path = self.save_dir / f"{self.model_name}_metadata.json"
        with open(path, "w") as f:
            json.dump(meta, f, indent=2, default=str)

        logger.debug(f"Metadata saved -> {path}")
        return path

    def load_metadata(self) -> dict:
        """Load metadata JSON for this model."""
        path = self.save_dir / f"{self.model_name}_metadata.json"
        if not path.exists():
            logger.warning(f"No metadata found at {path}")
            return {}
        with open(path, "r") as f:
            return json.load(f)

    def get_save_path(self, extension: str) -> Path:
        """Returns full model file path with given extension."""
        return self.save_dir / f"{self.model_name}{extension}"

    def summary(self) -> dict:
        """Returns a summary of the model state."""
        return {
            "model_name": self.model_name,
            "timeframe":  self.timeframe,
            "is_trained": self.is_trained,
            "save_dir":   str(self.save_dir),
            "metadata":   self.metadata,
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"model={self.model_name}, "
            f"timeframe={self.timeframe}, "
            f"trained={self.is_trained})"
        )
