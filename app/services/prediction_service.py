import numpy as np
from datetime import datetime, timezone
from typing import Any, Optional

from app.core.constants import (
    KEY_SYMBOL,
    KEY_TIMEFRAME,
    KEY_SIGNAL,
    KEY_CONFIDENCE,
    KEY_PROBABILITY,
    KEY_MODEL_USED,
    KEY_TIMESTAMP,
    CACHE_PREFIX,
    CACHE_PREDICTION_TTL,
    INTRADAY_HORIZONS,
    INTRADAY_MODEL_TIMEFRAME,
    PRECOMPUTED_TIMEFRAMES,
    CACHE_TTL_INTRADAY,
    CACHE_TTL_PRECOMPUTED,
)
from app.core.logger import get_logger
from app.services.model_loader import ModelLoader
from app.services.signal_service import SignalService
from app.services.timeframe_handler import TimeframeHandler
from storage.cache import Cache

logger = get_logger(__name__)

# Core timeframes for multi-timeframe alignment
CORE_TIMEFRAMES = ["today", "weekly", "monthly"]


class PredictionService:
    """
    Orchestrates the full prediction pipeline:
    cache check -> feature build -> model inference -> signal generation -> cache store
    """

    def __init__(
        self,
        model_loader:   ModelLoader,
        signal_service: SignalService,
        cache:          Cache,
        db:             Any = None,
    ):
        self.model_loader      = model_loader
        self.signal_service    = signal_service
        self.cache             = cache
        self.db                = db
        self.timeframe_handler = TimeframeHandler()

    async def predict(
        self,
        symbol:        str,
        timeframe:     str,
        force_refresh: bool = False,
    ) -> dict:
        """
        Main prediction entry point.
        Returns full prediction result dict.
        """
        cache_key = self._build_cache_key(symbol, timeframe)

        # ── 1. Cache check ────────────────────────────────────────────────────
        if not force_refresh:
            cached = self.cache.get(cache_key)
            if cached:
                logger.info(f"Cache hit -> {cache_key}")
                return cached

        # ── 2. Load model ─────────────────────────────────────────────────────
        model, model_name = self.model_loader.load(timeframe)

        # ── 3. Build features ─────────────────────────────────────────────────
        features = await self.timeframe_handler.build_features(
            symbol=symbol,
            timeframe=timeframe,
        )

        # ── 4. Run inference ──────────────────────────────────────────────────
        raw_output = self._run_inference(model, model_name, features)

        # ── 5. Generate signal ────────────────────────────────────────────────
        signal_data = self.signal_service.generate(raw_output, model_name)

        # ── 6. Build result ───────────────────────────────────────────────────
        result = {
            KEY_SYMBOL:      symbol,
            KEY_TIMEFRAME:   timeframe,
            KEY_SIGNAL:      signal_data["signal"],
            KEY_CONFIDENCE:  signal_data["confidence"],
            KEY_PROBABILITY: signal_data["probability"],
            KEY_MODEL_USED:  model_name,
            KEY_TIMESTAMP:   datetime.now(timezone.utc).isoformat(),
        }

        # ── 7. Store in cache ─────────────────────────────────────────────────
        self.cache.set(cache_key, result, ttl=CACHE_PREDICTION_TTL)
        logger.info(
            f"Prediction complete -> "
            f"symbol={symbol} "
            f"timeframe={timeframe} "
            f"signal={result[KEY_SIGNAL]} "
            f"confidence={result[KEY_CONFIDENCE]}"
        )

        return result

    # ─── Hybrid Prediction (Intraday vs Precomputed routing) ──────────────────

    async def predict_hybrid(
        self,
        symbol:        str,
        timeframe:     str = "today",
        horizon:       Optional[int] = None,
        force_refresh: bool = False,
    ) -> dict:
        """
        Smart routing:
          - If timeframe='intraday' or horizon is specified → live inference
          - If timeframe in precomputed list → fetch from DB (or fallback to live)

        Args:
            symbol:        ticker e.g. "RELIANCE.NS"
            timeframe:     'intraday' or standard timeframe
            horizon:       intraday horizon in minutes (10, 30, 60, 120, 180, 240)
            force_refresh: bypass cache

        Returns:
            Prediction dict with signal, confidence, probability
        """
        is_intraday = (
            timeframe == "intraday"
            or (horizon is not None and horizon in INTRADAY_HORIZONS)
        )

        if is_intraday:
            h = horizon or 30  # default 30 min
            return await self.predict_intraday(
                symbol=symbol,
                horizon_minutes=h,
                force_refresh=force_refresh,
            )
        else:
            return await self.predict_precomputed(
                symbol=symbol,
                timeframe=timeframe,
                force_refresh=force_refresh,
            )

    # ─── Intraday Live Inference ──────────────────────────────────────────────

    async def predict_intraday(
        self,
        symbol:          str,
        horizon_minutes: int = 30,
        force_refresh:   bool = False,
    ) -> dict:
        """
        Live intraday inference:
          1. Check short-TTL cache (2 min)
          2. Fetch latest candles
          3. Run model inference using 'today' model
          4. Return prediction with horizon label

        Uses the 'today' model since no separate intraday model exists.
        The difference is purely in cache TTL and response labeling.
        """
        if horizon_minutes not in INTRADAY_HORIZONS:
            raise ValueError(
                f"Invalid horizon: {horizon_minutes}m. "
                f"Supported: {INTRADAY_HORIZONS}"
            )

        cache_key = self._build_intraday_cache_key(symbol, horizon_minutes)

        # ── 1. Short-TTL cache check ──────────────────────────────────────────
        if not force_refresh:
            cached = self.cache.get(cache_key)
            if cached:
                logger.info(f"Intraday cache hit -> {cache_key}")
                return cached

        # ── 2. Load model (use 'today' model for intraday) ────────────────────
        model, model_name = self.model_loader.load(INTRADAY_MODEL_TIMEFRAME)

        # ── 3. Build features from latest data ────────────────────────────────
        features = await self.timeframe_handler.build_features(
            symbol=symbol,
            timeframe=INTRADAY_MODEL_TIMEFRAME,
        )

        # ── 4. Run inference ──────────────────────────────────────────────────
        raw_output = self._run_inference(model, model_name, features)

        # ── 5. Generate signal ────────────────────────────────────────────────
        signal_data = self.signal_service.generate(raw_output, model_name)

        # ── 6. Build result with intraday labels ──────────────────────────────
        result = {
            KEY_SYMBOL:      symbol,
            KEY_TIMEFRAME:   "intraday",
            "horizon":       f"{horizon_minutes}m",
            "horizon_minutes": horizon_minutes,
            KEY_SIGNAL:      signal_data["signal"],
            KEY_CONFIDENCE:  signal_data["confidence"],
            KEY_PROBABILITY: signal_data["probability"],
            KEY_MODEL_USED:  model_name,
            KEY_TIMESTAMP:   datetime.now(timezone.utc).isoformat(),
            "source":        "live",
        }

        # ── 7. Cache with short TTL ───────────────────────────────────────────
        self.cache.set(cache_key, result, ttl=CACHE_TTL_INTRADAY)
        logger.info(
            f"Intraday prediction -> "
            f"symbol={symbol} "
            f"horizon={horizon_minutes}m "
            f"signal={result[KEY_SIGNAL]} "
            f"confidence={result[KEY_CONFIDENCE]}"
        )

        return result

    # ─── Precomputed Prediction (DB Fetch) ────────────────────────────────────

    async def predict_precomputed(
        self,
        symbol:        str,
        timeframe:     str = "today",
        force_refresh: bool = False,
    ) -> dict:
        """
        Fetches precomputed prediction from DB.
        Falls back to live inference if no precomputed result exists.

        Flow:
          1. Check long-TTL cache (1 hour)
          2. Query DB for latest stored prediction
          3. If not found → fallback to live predict()
        """
        cache_key = f"{CACHE_PREFIX}{symbol.upper()}:{timeframe}:precomputed"

        # ── 1. Long-TTL cache check ───────────────────────────────────────────
        if not force_refresh:
            cached = self.cache.get(cache_key)
            if cached:
                logger.info(f"Precomputed cache hit -> {cache_key}")
                return cached

        # ── 2. Query DB ───────────────────────────────────────────────────────
        db_result = None
        if self.db:
            try:
                db_result = self.db.get_latest_prediction(
                    symbol=symbol,
                    timeframe=timeframe,
                )
            except Exception as e:
                logger.warning(f"DB fetch failed for {symbol}/{timeframe}: {e}")

        if db_result:
            # Add source indicator
            db_result["source"] = "precomputed"
            db_result.setdefault(KEY_TIMESTAMP, datetime.now(timezone.utc).isoformat())

            # Cache with long TTL
            self.cache.set(cache_key, db_result, ttl=CACHE_TTL_PRECOMPUTED)
            logger.info(
                f"Precomputed prediction loaded from DB -> "
                f"symbol={symbol} timeframe={timeframe}"
            )
            return db_result

        # ── 3. Fallback to live prediction ────────────────────────────────────
        logger.info(
            f"No precomputed prediction for {symbol}/{timeframe} "
            f"-> falling back to live inference"
        )
        result = await self.predict(
            symbol=symbol,
            timeframe=timeframe,
            force_refresh=True,
        )
        result["source"] = "live_fallback"
        return result

    # ─── Store Precomputed Predictions ─────────────────────────────────────────

    async def store_precomputed(
        self,
        symbol:    str,
        timeframe: str,
    ) -> dict:
        """
        Runs live prediction and stores result in DB for later retrieval.
        Called by Celery after market close.
        """
        result = await self.predict(
            symbol=symbol,
            timeframe=timeframe,
            force_refresh=True,
        )

        # Save to DB
        if self.db:
            try:
                self.db.save_prediction(result)
                logger.info(
                    f"Precomputed prediction stored -> "
                    f"symbol={symbol} timeframe={timeframe}"
                )
            except Exception as e:
                logger.error(f"Failed to store precomputed prediction: {e}")

        return result

    # ─── Full Prediction (Multi-Timeframe + Alignment) ────────────────────────

    async def predict_full(
        self,
        symbol:        str,
        force_refresh: bool = False,
    ) -> dict:
        """
        Runs predictions across all core timeframes (day/week/month),
        computes alignment score, and generates final BUY/HOLD/AVOID signal.

        Steps:
          1. Run predict() for each core timeframe
          2. Optionally compute sector average predictions
          3. Pass all results through AlignmentService
          4. Return structured multi-timeframe result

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
                "timestamp": "2026-05-02T..."
            }
        """
        from app.services.alignment_service import AlignmentService

        logger.info(f"Full prediction started -> symbol={symbol}")

        # ── 1. Run predictions across all core timeframes ─────────────────────
        per_tf_predictions = {}
        for tf in CORE_TIMEFRAMES:
            try:
                result = await self.predict(
                    symbol=symbol,
                    timeframe=tf,
                    force_refresh=force_refresh,
                )
                per_tf_predictions[tf] = result
            except Exception as e:
                logger.warning(
                    f"Prediction failed for {symbol}/{tf}: {e} -- skipping"
                )

        if not per_tf_predictions:
            raise RuntimeError(
                f"No predictions could be generated for {symbol} "
                f"across any timeframe"
            )

        # ── 2. Attempt sector predictions (non-critical) ──────────────────────
        sector_predictions = None
        try:
            sector_predictions = await self._get_sector_predictions(
                symbol, force_refresh
            )
        except Exception as e:
            logger.debug(f"Sector predictions not available: {e}")

        # ── 3. Compute alignment + final signal ──────────────────────────────
        alignment_svc = AlignmentService()
        full_result   = alignment_svc.compute_full_signal(
            symbol=symbol,
            predictions=per_tf_predictions,
            sector_predictions=sector_predictions,
        )

        # Add timestamp
        full_result["timestamp"] = datetime.now(timezone.utc).isoformat()

        # ── 4. Cache the full result ──────────────────────────────────────────
        cache_key = f"{CACHE_PREFIX}{symbol.upper()}:full"
        self.cache.set(cache_key, full_result, ttl=CACHE_PREDICTION_TTL)

        logger.info(
            f"Full prediction complete -> "
            f"symbol={symbol} "
            f"alignment={full_result['alignment_score']} "
            f"signal={full_result['final_signal']}"
        )

        return full_result

    # ─── Sector Average Predictions ───────────────────────────────────────────

    async def _get_sector_predictions(
        self,
        symbol:        str,
        force_refresh: bool = False,
    ) -> dict:
        """
        Computes average sector prediction for alignment comparison.
        Gets predictions for all stocks in the same sector and averages them.

        Returns:
            {timeframe: {"signal": "UP/DOWN/HOLD", "confidence": 0.65}}
        """
        from app.services.alignment_service import AlignmentService

        peers = AlignmentService.get_sector_peers(symbol)

        if not peers:
            return None

        # Limit to 3 peers max for speed
        peers = peers[:3]

        sector_results = {}
        for tf in CORE_TIMEFRAMES:
            up_probs   = []
            down_probs = []

            for peer in peers:
                try:
                    result = await self.predict(
                        symbol=peer,
                        timeframe=tf,
                        force_refresh=False,  # always use cache for peers
                    )
                    prob = result.get(KEY_PROBABILITY, {})
                    up_probs.append(prob.get("up", 0.5))
                    down_probs.append(prob.get("down", 0.5))
                except Exception:
                    pass  # skip failed peers silently

            if up_probs:
                avg_up   = sum(up_probs)   / len(up_probs)
                avg_down = sum(down_probs) / len(down_probs)

                from app.core.constants import SIGNAL_UP, SIGNAL_DOWN, SIGNAL_HOLD
                if avg_up > avg_down and max(avg_up, avg_down) > 0.55:
                    signal = SIGNAL_UP
                elif avg_down > avg_up and max(avg_up, avg_down) > 0.55:
                    signal = SIGNAL_DOWN
                else:
                    signal = SIGNAL_HOLD

                sector_results[tf] = {
                    "signal":     signal,
                    "confidence": round(max(avg_up, avg_down), 4),
                }

        return sector_results if sector_results else None

    # ─── Private Helpers ──────────────────────────────────────────────────────

    def _run_inference(
        self,
        model:      Any,
        model_name: str,
        features:   np.ndarray,
    ) -> np.ndarray:
        """
        Runs model inference and returns raw probability output.
        Applies the model's specific scaler before inference.
        """
        from app.core.constants import MODEL_XGBOOST, MODEL_LSTM, MODEL_TRANSFORMER

        try:
            # ── 1. Apply Scaler (if attached) ─────────────────────────────────
            X = features.copy()
            
            # Safety scrub for Inf/NaN
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            
            if hasattr(model, "scaler") and model.scaler is not None:
                if model_name == MODEL_XGBOOST:
                    # XGBoost scaler expects (n_samples, n_features)
                    X = X.reshape(1, -1)
                    X = model.scaler.transform(X)
                else:
                    # LSTM/Transformer scaler expects (n_samples, n_features)
                    # and our features are (seq_len, n_features)
                    X = model.scaler.transform(X)
                logger.debug(f"Applied model-specific scaler to {model_name} features")

            # ── 2. Model Inference ────────────────────────────────────────────
            if model_name == MODEL_XGBOOST:
                X = X.reshape(1, -1) if X.ndim == 1 else X
                return model.predict_proba(X)

            elif model_name in (MODEL_LSTM, MODEL_TRANSFORMER):
                import torch
                x_tensor = torch.tensor(X, dtype=torch.float32)

                # Ensure shape: (batch=1, seq_len, input_size)
                if x_tensor.dim() == 2:
                    x_tensor = x_tensor.unsqueeze(0)
                elif x_tensor.dim() == 1:
                    x_tensor = x_tensor.unsqueeze(0).unsqueeze(0)

                with torch.no_grad():
                    output = model.network(x_tensor.to(model.device))

                import torch.nn.functional as F
                return F.softmax(output, dim=-1).cpu().numpy()

            else:
                raise ValueError(f"Unsupported model for inference: {model_name}")

        except Exception as e:
            logger.error(f"Inference failed: {e}", exc_info=True)
            raise RuntimeError(f"Model inference error: {e}")

    def _build_cache_key(self, symbol: str, timeframe: str) -> str:
        return f"{CACHE_PREFIX}{symbol.upper()}:{timeframe}"

    def _build_intraday_cache_key(self, symbol: str, horizon_minutes: int) -> str:
        return f"{CACHE_PREFIX}{symbol.upper()}:intraday:{horizon_minutes}m"
