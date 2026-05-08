import numpy as np
from typing import Any

from app.core.constants import (
    SIGNAL_UP,
    SIGNAL_DOWN,
    SIGNAL_HOLD,
)
from app.core.config import get_api_config
from app.core.logger import get_logger

logger = get_logger(__name__)


class SignalService:
    """
    Converts raw model output probabilities -> UP / DOWN / HOLD signal
    with a confidence score.
    """

    def __init__(self):
        cfg = get_api_config()
        self.confidence_threshold: float = cfg.get(
            "prediction", {}
        ).get("confidence_threshold", 0.55)

    def generate(
        self,
        model_output: Any,
        model_name: str,
    ) -> dict:
        """
        Takes raw model output and returns structured signal dict.

        Returns:
            {
                "signal":      "UP" | "DOWN" | "HOLD",
                "confidence":  0.72,
                "probability": {"up": 0.72, "down": 0.28}
            }
        """
        prob_up, prob_down = self._extract_probabilities(model_output, model_name)

        probability = {
            "up":   round(prob_up, 4),
            "down": round(prob_down, 4),
        }

        confidence = max(prob_up, prob_down)
        signal     = self._resolve_signal(prob_up, prob_down, confidence)

        logger.debug(
            f"Signal generated -> signal={signal} "
            f"confidence={confidence:.4f} probs={probability}"
        )

        return {
            "signal":      signal,
            "confidence":  round(confidence, 4),
            "probability": probability,
        }

    # ─── Private Helpers ──────────────────────────────────────────────────────

    def _extract_probabilities(
        self,
        model_output: Any,
        model_name:   str,
    ) -> tuple[float, float]:
        """
        All models return np.ndarray of shape (1, 2) via predict_proba().
        Column 0 = P(DOWN), Column 1 = P(UP)
        """
        try:
            proba     = np.array(model_output)
            prob_down = float(proba[0][0])
            prob_up   = float(proba[0][1])

            # Clamp to valid probability range
            prob_up   = max(0.0, min(1.0, prob_up))
            prob_down = max(0.0, min(1.0, prob_down))

            return prob_up, prob_down

        except Exception as e:
            logger.error(f"Failed to extract probabilities: {e}", exc_info=True)
            raise RuntimeError(f"Signal extraction failed: {e}")

    def _resolve_signal(
        self,
        prob_up:    float,
        prob_down:  float,
        confidence: float,
    ) -> str:
        """Returns UP / DOWN / HOLD based on confidence threshold."""
        if confidence < self.confidence_threshold:
            return SIGNAL_HOLD
        return SIGNAL_UP if prob_up > prob_down else SIGNAL_DOWN
