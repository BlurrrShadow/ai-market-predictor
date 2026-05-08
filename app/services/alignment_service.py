"""
Alignment Service — Post-processing layer for multi-timeframe predictions.

Takes raw model outputs across timeframes and computes:
  - Per-timeframe direction + confidence
  - Sector alignment (average of stocks in same sector)
  - Timeframe agreement (day/week/month consistency)
  - Overall alignment score (0-100)
  - Final actionable signal: BUY / HOLD / AVOID

This does NOT modify or retrain any models.
"""

from typing import Optional
from app.core.constants import (
    SIGNAL_UP,
    SIGNAL_DOWN,
    SIGNAL_HOLD,
    SECTOR_MAP,
    get_sector_id,
)
from app.core.logger import get_logger

logger = get_logger(__name__)

# ─── Final Signal Constants ───────────────────────────────────────────────────
SIGNAL_BUY   = "BUY"
SIGNAL_SELL  = "SELL"
# SIGNAL_HOLD already exists in constants

# Timeframes to use for alignment (core 3)
ALIGNMENT_TIMEFRAMES = ["today", "weekly", "monthly"]


class AlignmentService:
    """
    Computes alignment scores and generates final user-facing signals
    from raw per-timeframe model predictions.
    """

    def __init__(self, confidence_threshold: float = 0.55):
        self.confidence_threshold = confidence_threshold

    # ─── Public API ───────────────────────────────────────────────────────────

    def compute_full_signal(
        self,
        symbol:      str,
        predictions: dict,
        sector_predictions: Optional[dict] = None,
    ) -> dict:
        """
        Main entry point. Takes per-timeframe predictions and returns
        the full alignment result.

        Args:
            symbol:             ticker e.g. "RELIANCE.NS"
            predictions:        {timeframe: {signal, confidence, probability}}
            sector_predictions: optional {timeframe: {signal, confidence, probability}}
                                derived from sector index or sector average

        Returns:
            {
                "symbol": "RELIANCE.NS",
                "predictions": {
                    "day":   {"direction": "UP",   "confidence": 63},
                    "week":  {"direction": "UP",   "confidence": 68},
                    "month": {"direction": "DOWN", "confidence": 55},
                },
                "sector_alignment": 72,
                "timeframe_agreement": 67,
                "alignment_score": 78,
                "final_signal": "BUY",
            }
        """
        # ── 1. Normalize predictions into clean per-timeframe structure ───────
        per_tf = self._normalize_predictions(predictions)

        # ── 2. Compute timeframe agreement ────────────────────────────────────
        tf_agreement = self._compute_timeframe_agreement(per_tf)

        # ── 3. Compute sector alignment ───────────────────────────────────────
        sector_alignment = self._compute_sector_alignment(
            per_tf, sector_predictions
        )

        # ── 4. Compute overall alignment score ────────────────────────────────
        alignment_score = self._compute_alignment_score(
            per_tf, tf_agreement, sector_alignment
        )

        # ── 5. Determine final signal ─────────────────────────────────────────
        final_signal = self._determine_final_signal(
            per_tf, alignment_score
        )

        result = {
            "symbol":              symbol,
            "predictions":         per_tf,
            "sector_alignment":    sector_alignment,
            "timeframe_agreement": tf_agreement,
            "alignment_score":     alignment_score,
            "final_signal":        final_signal,
        }

        logger.info(
            f"Alignment computed -> "
            f"symbol={symbol} "
            f"alignment={alignment_score} "
            f"signal={final_signal}"
        )
        return result

    # ─── Private: Normalize ───────────────────────────────────────────────────

    def _normalize_predictions(self, predictions: dict) -> dict:
        """
        Converts raw model output into clean per-timeframe structure.
        Maps internal timeframe names to user-facing names.
        Confidence is normalized to 0-100 scale.
        """
        tf_label_map = {
            "today":     "day",
            "weekly":    "week",
            "monthly":   "month",
            "quarterly": "quarter",
            "yearly":    "year",
        }

        result = {}
        for tf_key, pred in predictions.items():
            label = tf_label_map.get(tf_key, tf_key)

            if isinstance(pred, dict) and "signal" in pred:
                direction  = pred.get("signal", SIGNAL_HOLD)
                # confidence from model is 0.0-1.0, normalize to 0-100
                raw_conf   = pred.get("confidence", 0.5)
                confidence = round(raw_conf * 100)
            else:
                direction  = SIGNAL_HOLD
                confidence = 50

            result[label] = {
                "direction":  direction,
                "confidence": confidence,
            }

        return result

    # ─── Private: Timeframe Agreement ─────────────────────────────────────────

    def _compute_timeframe_agreement(self, per_tf: dict) -> int:
        """
        Measures how consistently the timeframes agree on direction.

        Score logic:
          - All agree UP or DOWN → 100
          - 2 of 3 agree → 67
          - All disagree / all HOLD → 33
          - Mixed with HOLD → proportional

        Returns: 0-100 integer
        """
        core_labels = ["day", "week", "month"]
        directions  = []

        for label in core_labels:
            if label in per_tf:
                d = per_tf[label].get("direction", SIGNAL_HOLD)
                directions.append(d)

        if not directions:
            return 50  # no data

        # Count directional votes (ignore HOLD)
        up_count   = sum(1 for d in directions if d == SIGNAL_UP)
        down_count = sum(1 for d in directions if d == SIGNAL_DOWN)
        hold_count = sum(1 for d in directions if d == SIGNAL_HOLD)
        total      = len(directions)

        # All agree on one direction
        if up_count == total or down_count == total:
            return 100

        # Strong majority
        majority = max(up_count, down_count)
        if majority >= 2 and total >= 3:
            return 75

        # Weak agreement
        if majority >= 1 and hold_count >= 1:
            return 50

        # Conflicting signals (UP and DOWN both present)
        if up_count > 0 and down_count > 0:
            return 25

        return 33

    # ─── Private: Sector Alignment ────────────────────────────────────────────

    def _compute_sector_alignment(
        self,
        per_tf:             dict,
        sector_predictions: Optional[dict] = None,
    ) -> int:
        """
        Measures how well the stock's prediction aligns with its sector.

        If sector_predictions provided:
          - Compare direction agreement across timeframes
        If not available:
          - Return neutral score (50) — no penalty for missing data

        Returns: 0-100 integer
        """
        if not sector_predictions:
            return 50  # neutral — no sector data available

        tf_label_map = {
            "today": "day", "weekly": "week", "monthly": "month",
        }

        agreements  = 0
        comparisons = 0

        for tf_key, label in tf_label_map.items():
            if label in per_tf and tf_key in sector_predictions:
                stock_dir  = per_tf[label].get("direction", SIGNAL_HOLD)
                sector_raw = sector_predictions.get(tf_key, {})
                sector_dir = sector_raw.get("signal", SIGNAL_HOLD)

                comparisons += 1
                if stock_dir == sector_dir:
                    agreements += 1
                elif stock_dir == SIGNAL_HOLD or sector_dir == SIGNAL_HOLD:
                    agreements += 0.5  # partial credit for HOLD

        if comparisons == 0:
            return 50

        return round((agreements / comparisons) * 100)

    # ─── Private: Alignment Score ─────────────────────────────────────────────

    def _compute_alignment_score(
        self,
        per_tf:           dict,
        tf_agreement:     int,
        sector_alignment: int,
    ) -> int:
        """
        Computes overall alignment score (0-100).

        Formula:
          alignment = (avg_confidence * 0.4)
                    + (timeframe_agreement * 0.35)
                    + (sector_alignment * 0.25)

        Weights:
          - 40% model confidence (how sure the model is)
          - 35% timeframe agreement (are day/week/month aligned?)
          - 25% sector alignment (does the sector agree?)
        """
        # Average confidence across available timeframes
        confidences = [
            pred["confidence"]
            for pred in per_tf.values()
            if "confidence" in pred
        ]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 50

        score = (
            avg_confidence     * 0.40 +
            tf_agreement       * 0.35 +
            sector_alignment   * 0.25
        )

        return round(min(100, max(0, score)))

    # ─── Private: Final Signal ────────────────────────────────────────────────

    def _determine_final_signal(
        self,
        per_tf:          dict,
        alignment_score: int,
    ) -> str:
        """
        Determines the final actionable signal:
          BUY   — high alignment + bullish direction
          HOLD  — mixed signals or low confidence
          AVOID — high alignment + bearish direction

        Logic:
          1. Determine dominant direction from core timeframes
          2. Apply alignment threshold
        """
        # Count directional votes
        core_labels = ["day", "week", "month"]
        up_count    = 0
        down_count  = 0

        for label in core_labels:
            if label in per_tf:
                d = per_tf[label].get("direction", SIGNAL_HOLD)
                if d == SIGNAL_UP:
                    up_count += 1
                elif d == SIGNAL_DOWN:
                    down_count += 1

        # Determine dominant direction
        if up_count > down_count:
            dominant = "bullish"
        elif down_count > up_count:
            dominant = "bearish"
        else:
            dominant = "neutral"

        # Apply alignment threshold
        if alignment_score >= 65 and dominant == "bullish":
            return SIGNAL_BUY
        elif alignment_score >= 65 and dominant == "bearish":
            return SIGNAL_SELL
        elif alignment_score >= 50 and dominant == "bullish":
            return SIGNAL_BUY
        elif alignment_score >= 50 and dominant == "bearish":
            return SIGNAL_SELL
        else:
            return SIGNAL_HOLD

    # ─── Utility: Get sector peers ────────────────────────────────────────────

    @staticmethod
    def get_sector_peers(symbol: str) -> list[str]:
        """Returns all symbols in the same sector as the given symbol."""
        sector = get_sector_id(symbol)
        return [
            sym for sym, sec in SECTOR_MAP.items()
            if sec == sector and sym.upper() != symbol.upper()
        ]
