import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from app.core.logger import get_logger

logger = get_logger(__name__)


class ModelMetrics:
    """
    Computes all evaluation metrics for binary classification.
    Used by Trainer, CrossValidator, and PerformanceReport.

    All methods accept:
        y_true: np.ndarray of true labels  (0 = DOWN, 1 = UP)
        y_pred: np.ndarray of predictions  (0 = DOWN, 1 = UP)
        y_prob: np.ndarray of probabilities shape (n, 2) — optional
    """

    # ─── Core Metrics ─────────────────────────────────────────────────────────

    def compute_all(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray = None,
    ) -> dict:
        """
        Returns full metrics dict:
            accuracy, precision, recall, f1, auc,
            confusion_matrix, classification_report
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        metrics = {
            "accuracy":  self.accuracy(y_true, y_pred),
            "precision": self.precision(y_true, y_pred),
            "recall":    self.recall(y_true, y_pred),
            "f1":        self.f1(y_true, y_pred),
            "auc":       self.auc(y_true, y_prob) if y_prob is not None else None,
            "confusion_matrix":       self.confusion(y_true, y_pred),
            "classification_report":  self.report(y_true, y_pred),
        }

        logger.debug(
            f"Metrics -> "
            f"acc={metrics['accuracy']} "
            f"f1={metrics['f1']} "
            f"auc={metrics['auc']}"
        )
        return metrics

    def accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return round(float(accuracy_score(y_true, y_pred)), 4)

    def precision(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return round(float(precision_score(
            y_true, y_pred,
            zero_division=0,
            average="binary",
        )), 4)

    def recall(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return round(float(recall_score(
            y_true, y_pred,
            zero_division=0,
            average="binary",
        )), 4)

    def f1(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return round(float(f1_score(
            y_true, y_pred,
            zero_division=0,
            average="binary",
        )), 4)

    def auc(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
    ) -> float:
        """
        ROC AUC score.
        Accepts y_prob of shape (n,) or (n, 2).
        """
        try:
            prob = (
                y_prob[:, 1]
                if y_prob.ndim == 2
                else y_prob
            )
            return round(float(roc_auc_score(y_true, prob)), 4)
        except Exception as e:
            logger.warning(f"AUC computation failed: {e}")
            return None

    def confusion(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict:
        """
        Returns confusion matrix as dict for easy JSON serialization.
        {
            "tn": 40, "fp": 10,
            "fn": 8,  "tp": 42
        }
        """
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            return {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        return {"raw": cm.tolist()}

    def report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> str:
        """Returns sklearn classification report as string."""
        return classification_report(
            y_true, y_pred,
            target_names = ["DOWN", "UP"],
            zero_division = 0,
        )

    # ─── Trading Specific ─────────────────────────────────────────────────────

    def directional_accuracy(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> float:
        """
        Percentage of times predicted direction matches actual.
        Same as accuracy for binary classification but named
        explicitly for trading context clarity.
        """
        return self.accuracy(y_true, y_pred)

    def precision_at_confidence(
        self,
        y_true:       np.ndarray,
        y_pred:       np.ndarray,
        y_prob:       np.ndarray,
        threshold:    float = 0.65,
    ) -> dict:
        """
        Precision when model is confident (prob >= threshold).
        High confidence predictions should be more reliable.
        """
        prob_max  = y_prob.max(axis=1) if y_prob.ndim == 2 else y_prob
        confident = prob_max >= threshold

        if confident.sum() == 0:
            return {
                "threshold":       threshold,
                "confident_count": 0,
                "precision":       None,
            }

        y_true_conf = y_true[confident]
        y_pred_conf = y_pred[confident]

        return {
            "threshold":       threshold,
            "confident_count": int(confident.sum()),
            "confident_pct":   round(float(confident.mean()) * 100, 2),
            "precision":       self.precision(y_true_conf, y_pred_conf),
            "accuracy":        self.accuracy(y_true_conf, y_pred_conf),
        }

    def signal_distribution(self, y_pred: np.ndarray) -> dict:
        """Returns distribution of UP / DOWN predictions."""
        total  = len(y_pred)
        n_up   = int((y_pred == 1).sum())
        n_down = int((y_pred == 0).sum())
        return {
            "total":    total,
            "up":       n_up,
            "down":     n_down,
            "up_pct":   round(n_up   / total * 100, 2) if total else 0,
            "down_pct": round(n_down / total * 100, 2) if total else 0,
        }
