import numpy as np
from datetime import datetime, timezone
from typing import Optional

from app.core.constants import (
    TIMEFRAMES,
    MODEL_XGBOOST,
    MODEL_LSTM,
    MODEL_TRANSFORMER,
    SIGNAL_UP,
    SIGNAL_DOWN,
    SIGNAL_HOLD,
    KEY_SYMBOL,
    KEY_TIMEFRAME,
    KEY_SIGNAL,
    KEY_CONFIDENCE,
    KEY_PROBABILITY,
    KEY_MODEL_USED,
    KEY_TIMESTAMP,
)
from app.core.config import get_api_config
from app.core.logger import get_logger
from models.inference.load_model import registry

logger = get_logger(__name__)


class Predictor:
    """
    Standalone predictor for use in scripts, workers, and backtesting.

    Differs from app/services/prediction_service.py:
      - No FastAPI dependency
      - No Redis cache
      - Uses ModelRegistry directly
      - Can run in batch mode across symbols + timeframes
    """

    def __init__(self):
        cfg = get_api_config()
        self.confidence_threshold = (
            cfg.get("prediction", {}).get("confidence_threshold", 0.55)
        )

    # ─── Public API ───────────────────────────────────────────────────────────

    def predict(
        self,
        symbol:    str,
        timeframe: str,
        features:  np.ndarray,
    ) -> dict:
        """
        Run inference for a single symbol + timeframe.

        Args:
            symbol:    ticker e.g. "AAPL"
            timeframe: one of TIMEFRAMES
            features:  numpy array of shape (n_features,) or (seq_len, n_features)

        Returns:
            Full prediction result dict
        """
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"Invalid timeframe: {timeframe}")

        # ── Load model ────────────────────────────────────────────────────────
        model, model_name = registry.load(timeframe)

        # ── Run inference ─────────────────────────────────────────────────────
        proba      = self._run_inference(model, model_name, features)
        prob_up    = float(proba[0][1])
        prob_down  = float(proba[0][0])
        confidence = max(prob_up, prob_down)
        signal     = self._resolve_signal(prob_up, prob_down, confidence)

        result = {
            KEY_SYMBOL:      symbol,
            KEY_TIMEFRAME:   timeframe,
            KEY_SIGNAL:      signal,
            KEY_CONFIDENCE:  round(confidence, 4),
            KEY_PROBABILITY: {
                "up":   round(prob_up, 4),
                "down": round(prob_down, 4),
            },
            KEY_MODEL_USED:  model_name,
            KEY_TIMESTAMP:   datetime.now(timezone.utc).isoformat(),
        }

        logger.info(
            f"Prediction -> symbol={symbol} timeframe={timeframe} "
            f"signal={signal} confidence={confidence:.4f}"
        )
        return result

    def predict_batch(
        self,
        symbols:   list[str],
        timeframe: str,
        features_map: dict[str, np.ndarray],
    ) -> list[dict]:
        """
        Run inference for multiple symbols at once.

        Args:
            symbols:      list of ticker symbols
            timeframe:    shared timeframe for all symbols
            features_map: {symbol: features_array}

        Returns:
            List of prediction result dicts
        """
        results = []
        for symbol in symbols:
            if symbol not in features_map:
                logger.warning(f"No features for {symbol} — skipping")
                continue
            try:
                result = self.predict(
                    symbol    = symbol,
                    timeframe = timeframe,
                    features  = features_map[symbol],
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Prediction failed for {symbol}: {e}")
                results.append({
                    KEY_SYMBOL:    symbol,
                    KEY_TIMEFRAME: timeframe,
                    "error":       str(e),
                })
        return results

    def predict_all_timeframes(
        self,
        symbol:       str,
        features_map: dict[str, np.ndarray],
    ) -> dict[str, dict]:
        """
        Run predictions across all timeframes for a single symbol.

        Args:
            symbol:       ticker symbol
            features_map: {timeframe: features_array}

        Returns:
            {timeframe: prediction_result}
        """
        results = {}
        for timeframe in TIMEFRAMES:
            if timeframe not in features_map:
                logger.warning(f"No features for timeframe={timeframe} — skipping")
                continue
            try:
                results[timeframe] = self.predict(
                    symbol    = symbol,
                    timeframe = timeframe,
                    features  = features_map[timeframe],
                )
            except Exception as e:
                logger.error(f"Failed {symbol}/{timeframe}: {e}")
                results[timeframe] = {"error": str(e)}
        return results

    def explain(
        self,
        symbol:    str,
        timeframe: str,
        features:  np.ndarray,
        feature_names: Optional[list] = None,
    ) -> dict:
        """
        Returns feature importance for XGBoost predictions.
        For LSTM/Transformer returns raw output only (no SHAP yet).
        """
        model, model_name = registry.load(timeframe)

        if model_name == MODEL_XGBOOST:
            importance = model.feature_importance(feature_names)
            return {
                "model":      model_name,
                "symbol":     symbol,
                "timeframe":  timeframe,
                "importance": importance,
            }

        logger.warning(
            f"Feature explanation not supported for {model_name}. "
            f"Only XGBoost supports feature_importance()."
        )
        return {
            "model":   model_name,
            "note":    "Feature explanation not available for this model type",
        }

    # ─── Private ──────────────────────────────────────────────────────────────

    def _run_inference(
        self,
        model:      any,
        model_name: str,
        features:   np.ndarray,
    ) -> np.ndarray:
        """
        Returns proba array of shape (1, 2) -> [[P(DOWN), P(UP)]].
        Handles both sklearn-style and BaseModel-wrapped models.
        """
        try:
            features = np.array(features)

            if model_name == MODEL_XGBOOST:
                # sklearn API — direct predict_proba
                X = features.reshape(1, -1)
                return model.predict_proba(X)

            elif model_name in (MODEL_LSTM, MODEL_TRANSFORMER):
                # BaseModel wrapper with predict_proba
                if features.ndim == 1:
                    features = features.reshape(1, 1, -1)
                elif features.ndim == 2:
                    features = features[np.newaxis, :]    # (1, seq, features)
                return model.predict_proba(features)

            else:
                raise ValueError(f"Unsupported model for inference: {model_name}")

        except Exception as e:
            logger.error(f"Inference failed: {e}", exc_info=True)
            raise RuntimeError(f"Model inference error: {e}")

    def _resolve_signal(
        self,
        prob_up:    float,
        prob_down:  float,
        confidence: float,
    ) -> str:
        if confidence < self.confidence_threshold:
            return SIGNAL_HOLD
        return SIGNAL_UP if prob_up > prob_down else SIGNAL_DOWN


# ─── Singleton ────────────────────────────────────────────────────────────────
predictor = Predictor()
