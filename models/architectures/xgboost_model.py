import joblib
import numpy as np
from pathlib import Path
from typing import Optional

from xgboost import XGBClassifier

from app.core.config import get_model_params
from app.core.constants import MODEL_XGBOOST
from app.core.logger import get_logger
from models.base.base_model import BaseModel

logger = get_logger(__name__)


class XGBoostModel(BaseModel):
    """
    XGBoost binary classifier for market direction prediction.
    Best for tabular features (today, weekly timeframes).
    """

    def __init__(self, timeframe: str):
        super().__init__(model_name=MODEL_XGBOOST, timeframe=timeframe)
        self.params = get_model_params(MODEL_XGBOOST)

    # ─── Interface Implementation ─────────────────────────────────────────────

    def build(self, **kwargs) -> None:
        use_gpu = self.params.get("use_gpu", False)

        self.model = XGBClassifier(
            n_estimators          = self.params.get("n_estimators", 300),
            max_depth             = self.params.get("max_depth", 6),
            learning_rate         = self.params.get("learning_rate", 0.05),
            subsample             = self.params.get("subsample", 0.8),
            colsample_bytree      = self.params.get("colsample_bytree", 0.8),
            eval_metric           = self.params.get("eval_metric", "logloss"),
            early_stopping_rounds = self.params.get("early_stopping_rounds", 20),
            tree_method           = "gpu_hist" if use_gpu else "hist",
            random_state          = 42,
            n_jobs                = -1,
            verbosity             = 0,
        )
        logger.info(f"XGBoost model built -> timeframe={self.timeframe}")

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))

        # Calculate class weights for balancing (deep history data can be imbalanced)
        neg_count = np.sum(y_train == 0)
        pos_count = np.sum(y_train == 1)
        
        # Avoid division by zero
        scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0
        
        logger.info(f"XGBoost balancing -> neg: {neg_count}, pos: {pos_count}, weight: {scale_pos_weight:.4f}")
        
        # Update model params with the calculated weight
        self.model.set_params(scale_pos_weight=scale_pos_weight)

        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False,
        )

        self.is_trained = True

        # ── Training metrics ──────────────────────────────────────────────────
        train_preds = self.model.predict(X_train)
        train_acc   = float(np.mean(train_preds == y_train))

        metrics = {"train_accuracy": round(train_acc, 4)}

        if X_val is not None:
            val_preds = self.model.predict(X_val)
            val_acc   = float(np.mean(val_preds == y_val))
            metrics["val_accuracy"] = round(val_acc, 4)

        # Best iteration from early stopping
        if hasattr(self.model, "best_iteration"):
            metrics["best_iteration"] = self.model.best_iteration

        logger.info(f"XGBoost training complete -> {metrics}")
        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_trained()
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_trained()
        return self.model.predict_proba(X)

    def save(self) -> Path:
        path = self.get_save_path(".joblib")
        joblib.dump(self.model, path)
        logger.info(f"XGBoost model saved -> {path}")
        return path

    def load(self) -> None:
        path = self.get_save_path(".joblib")
        if not path.exists():
            raise FileNotFoundError(f"No saved XGBoost model at {path}")
        self.model      = joblib.load(path)
        self.is_trained = True
        logger.info(f"XGBoost model loaded -> {path}")

    # ─── XGBoost Specific ─────────────────────────────────────────────────────

    def feature_importance(self, feature_names: list = None) -> dict:
        """Returns feature importance scores sorted descending."""
        self._check_trained()
        scores = self.model.feature_importances_

        if feature_names:
            importance = dict(zip(feature_names, scores))
        else:
            importance = {f"f{i}": s for i, s in enumerate(scores)}

        return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    # ─── Private ──────────────────────────────────────────────────────────────

    def _check_trained(self):
        if not self.is_trained or self.model is None:
            raise RuntimeError("XGBoost model is not trained. Call train() first.")
