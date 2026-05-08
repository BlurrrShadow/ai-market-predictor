import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Optional
from scipy import stats

from app.core.logger import get_logger

logger = get_logger(__name__)


class DriftDetector:
    """
    Detects data drift and model performance drift.

    Two types of drift monitored:
      1. Feature drift   — input distribution has shifted (data drift)
      2. Prediction drift — model output distribution has shifted
      3. Performance drift — model accuracy/AUC has degraded over time

    Methods:
      - KS test      -> statistical test for distribution shift
      - PSI          -> Population Stability Index (industry standard)
      - CUSUM        -> sequential change detection for performance
    """

    # PSI thresholds (industry standard)
    PSI_OK       = 0.10    # < 0.10 -> no drift
    PSI_WARNING  = 0.20    # 0.10–0.20 -> minor drift
    PSI_CRITICAL = 0.20    # > 0.20 -> major drift — retrain needed

    # KS test p-value threshold
    KS_ALPHA = 0.05        # p < 0.05 -> distributions are significantly different

    def __init__(self, reference_window: int = 30):
        """
        Args:
            reference_window: days of reference data to compare against
        """
        self.reference_window = reference_window

    # ─── Feature Drift ────────────────────────────────────────────────────────

    def detect_feature_drift(
        self,
        reference: np.ndarray,
        current:   np.ndarray,
        feature_names: list = None,
    ) -> dict:
        """
        Detect feature distribution drift using KS test + PSI.

        Args:
            reference: historical feature array (n_ref, n_features)
            current:   recent feature array    (n_curr, n_features)

        Returns:
            Per-feature drift report + overall drift flag
        """
        if reference.ndim == 1:
            reference = reference.reshape(-1, 1)
        if current.ndim == 1:
            current = current.reshape(-1, 1)

        n_features    = reference.shape[1]
        feature_names = feature_names or [f"feature_{i}" for i in range(n_features)]
        results       = {}

        for i, name in enumerate(feature_names):
            ref_col  = reference[:, i]
            curr_col = current[:, i]

            ks_stat, ks_pval = stats.ks_2samp(ref_col, curr_col)
            psi_score        = self._compute_psi(ref_col, curr_col)
            drifted          = (ks_pval < self.KS_ALPHA) or (psi_score > self.PSI_WARNING)

            results[name] = {
                "ks_statistic":  round(float(ks_stat), 4),
                "ks_pvalue":     round(float(ks_pval), 4),
                "psi":           round(float(psi_score), 4),
                "drifted":       drifted,
                "severity":      self._psi_severity(psi_score),
            }

        # Overall drift flag if > 20% of features drifted
        drifted_features = sum(1 for r in results.values() if r["drifted"])
        drift_pct        = drifted_features / n_features

        report = {
            "timestamp":        datetime.now(timezone.utc).isoformat(),
            "type":             "feature_drift",
            "n_features":       n_features,
            "drifted_features": drifted_features,
            "drift_pct":        round(drift_pct * 100, 2),
            "overall_drift":    drift_pct > 0.20,
            "features":         results,
        }

        logger.info(
            f"Feature drift check -> "
            f"drifted={drifted_features}/{n_features} "
            f"overall={report['overall_drift']}"
        )
        return report

    # ─── Prediction Drift ─────────────────────────────────────────────────────

    def detect_prediction_drift(
        self,
        reference_probs: np.ndarray,
        current_probs:   np.ndarray,
    ) -> dict:
        """
        Detect drift in model output probability distribution.

        Args:
            reference_probs: historical P(UP) array
            current_probs:   recent P(UP) array
        """
        # Extract P(UP) if shape (n, 2)
        if reference_probs.ndim == 2:
            reference_probs = reference_probs[:, 1]
        if current_probs.ndim == 2:
            current_probs = current_probs[:, 1]

        ks_stat, ks_pval = stats.ks_2samp(reference_probs, current_probs)
        psi_score        = self._compute_psi(reference_probs, current_probs)

        ref_mean  = float(np.mean(reference_probs))
        curr_mean = float(np.mean(current_probs))
        mean_shift = abs(curr_mean - ref_mean)

        drifted = (ks_pval < self.KS_ALPHA) or (psi_score > self.PSI_WARNING)

        report = {
            "timestamp":        datetime.now(timezone.utc).isoformat(),
            "type":             "prediction_drift",
            "ks_statistic":     round(ks_stat, 4),
            "ks_pvalue":        round(ks_pval, 4),
            "psi":              round(psi_score, 4),
            "severity":         self._psi_severity(psi_score),
            "reference_mean":   round(ref_mean, 4),
            "current_mean":     round(curr_mean, 4),
            "mean_shift":       round(mean_shift, 4),
            "overall_drift":    drifted,
        }

        logger.info(
            f"Prediction drift check -> "
            f"psi={psi_score:.4f} "
            f"shift={mean_shift:.4f} "
            f"drifted={drifted}"
        )
        return report

    # ─── Performance Drift (CUSUM) ────────────────────────────────────────────

    def detect_performance_drift(
        self,
        accuracy_history: list[float],
        baseline_accuracy: float = None,
        cusum_threshold:   float = 5.0,
        drift_delta:       float = 0.02,
    ) -> dict:
        """
        Detect model accuracy degradation using CUSUM.

        CUSUM (Cumulative Sum) detects when running accuracy
        consistently falls below baseline.

        Args:
            accuracy_history:  list of daily accuracy values
            baseline_accuracy: expected accuracy (uses history mean if None)
            cusum_threshold:   sensitivity (lower = more sensitive)
            drift_delta:       minimum detectable drop (0.02 = 2%)
        """
        if len(accuracy_history) < 5:
            return {
                "type":          "performance_drift",
                "drifted":       False,
                "reason":        "Not enough history",
                "history_len":   len(accuracy_history),
            }

        acc    = np.array(accuracy_history)
        mu     = baseline_accuracy or float(np.mean(acc[:max(10, len(acc)//2)]))

        # CUSUM negative — detects downward drift
        cusum  = np.zeros(len(acc))
        for i in range(1, len(acc)):
            cusum[i] = max(0, cusum[i-1] - (acc[i] - mu + drift_delta))

        drift_point  = None
        drifted      = False
        for i, val in enumerate(cusum):
            if val > cusum_threshold:
                drift_point = i
                drifted     = True
                break

        recent_acc  = float(np.mean(acc[-7:])) if len(acc) >= 7 else float(np.mean(acc))
        acc_drop    = mu - recent_acc

        report = {
            "timestamp":        datetime.now(timezone.utc).isoformat(),
            "type":             "performance_drift",
            "overall_drift":    drifted,
            "baseline_accuracy": round(mu, 4),
            "recent_accuracy":   round(recent_acc, 4),
            "accuracy_drop":     round(acc_drop, 4),
            "drift_point_idx":   drift_point,
            "cusum_max":         round(float(cusum.max()), 4),
            "history_len":       len(acc),
            "recommendation":    "retrain" if drifted else "ok",
        }

        logger.info(
            f"Performance drift -> "
            f"drifted={drifted} "
            f"baseline={mu:.4f} "
            f"recent={recent_acc:.4f} "
            f"drop={acc_drop:.4f}"
        )
        return report

    # ─── Private ──────────────────────────────────────────────────────────────

    def _compute_psi(
        self,
        reference: np.ndarray,
        current:   np.ndarray,
        buckets:   int = 10,
    ) -> float:
        """
        Population Stability Index.
        PSI = Σ (actual% - expected%) × ln(actual% / expected%)
        """
        eps = 1e-6

        # Build buckets from reference distribution
        breakpoints = np.percentile(reference, np.linspace(0, 100, buckets + 1))
        breakpoints = np.unique(breakpoints)

        ref_counts  = np.histogram(reference, bins=breakpoints)[0]
        curr_counts = np.histogram(current,   bins=breakpoints)[0]

        ref_pct  = ref_counts  / (len(reference) + eps)
        curr_pct = curr_counts / (len(current)   + eps)

        # Clamp to avoid log(0)
        ref_pct  = np.clip(ref_pct,  eps, None)
        curr_pct = np.clip(curr_pct, eps, None)

        psi = float(np.sum((curr_pct - ref_pct) * np.log(curr_pct / ref_pct)))
        return max(0.0, psi)

    def _psi_severity(self, psi: float) -> str:
        if psi < self.PSI_OK:
            return "ok"
        elif psi < self.PSI_WARNING:
            return "warning"
        else:
            return "critical"
