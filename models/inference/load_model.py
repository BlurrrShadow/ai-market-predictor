from pathlib import Path
from typing import Any, Optional

import joblib
import torch

from app.core.config import get_model_for_timeframe, get_model_params
from app.core.constants import (
    MODELS_DIR,
    MODEL_XGBOOST,
    MODEL_LSTM,
    MODEL_TRANSFORMER,
    MODEL_ENSEMBLE,
    TIMEFRAMES,
)
from app.core.logger import get_logger

logger = get_logger(__name__)


class ModelRegistry:
    """
    Central model registry for inference.
    Loads, caches, and manages all trained models.

    Differs from app/services/model_loader.py:
      - This is a standalone registry used by scripts + workers
      - app/services/model_loader.py is FastAPI-specific (request-scoped)
      - This supports loading ALL timeframes at once
    """

    def __init__(self):
        self._registry: dict[str, tuple[Any, str]] = {}   # {timeframe: (model, model_name)}

    # ─── Public API ───────────────────────────────────────────────────────────

    def load(self, timeframe: str, force_reload: bool = False) -> tuple[Any, str]:
        """
        Load and cache model for a given timeframe.

        Returns:
            (model_object, model_name)
        """
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"Invalid timeframe: {timeframe}. Must be one of {TIMEFRAMES}")

        if timeframe in self._registry and not force_reload:
            logger.debug(f"Registry hit -> timeframe={timeframe}")
            return self._registry[timeframe]

        model_name = get_model_for_timeframe(timeframe)
        model      = self._load_model(model_name, timeframe)

        self._registry[timeframe] = (model, model_name)
        logger.info(f"Model registered -> timeframe={timeframe} model={model_name}")

        return model, model_name

    def load_all(self) -> dict[str, tuple[Any, str]]:
        """Load models for all timeframes. Returns full registry."""
        for timeframe in TIMEFRAMES:
            try:
                self.load(timeframe)
            except FileNotFoundError as e:
                logger.warning(f"Skipping {timeframe} — model not found: {e}")
            except Exception as e:
                logger.error(f"Failed to load model for {timeframe}: {e}")
        return self._registry

    def get(self, timeframe: str) -> Optional[tuple[Any, str]]:
        """Get model from registry without loading. Returns None if not loaded."""
        return self._registry.get(timeframe)

    def unload(self, timeframe: str = None) -> None:
        """Remove model(s) from registry to free memory."""
        if timeframe:
            self._registry.pop(timeframe, None)
            logger.info(f"Unloaded model -> timeframe={timeframe}")
        else:
            self._registry.clear()
            logger.info("All models unloaded from registry")

    def status(self) -> dict:
        """Returns load status for all timeframes."""
        return {
            tf: {
                "loaded":     tf in self._registry,
                "model_name": self._registry[tf][1] if tf in self._registry else None,
                "model_path": str(self._resolve_path(
                    get_model_for_timeframe(tf), tf
                )),
            }
            for tf in TIMEFRAMES
        }

    def is_loaded(self, timeframe: str) -> bool:
        return timeframe in self._registry

    # ─── Private ──────────────────────────────────────────────────────────────

    def _load_model(self, model_name: str, timeframe: str) -> Any:
        """Dispatch to correct loader based on model type."""
        path = self._resolve_path(model_name, timeframe)

        if not path.exists():
            raise FileNotFoundError(
                f"No saved model at {path}. "
                f"Train first: python scripts/train_model.py "
                f"--symbol AAPL --timeframe {timeframe}"
            )

        logger.info(f"Loading -> model={model_name} timeframe={timeframe} path={path}")

        if model_name == MODEL_XGBOOST:
            return self._load_xgboost(path)

        elif model_name == MODEL_LSTM:
            return self._load_lstm(path, timeframe)

        elif model_name == MODEL_TRANSFORMER:
            return self._load_transformer(path, timeframe)

        elif model_name == MODEL_ENSEMBLE:
            return self._load_ensemble(timeframe)

        else:
            raise ValueError(f"Unsupported model type: {model_name}")

    def _load_xgboost(self, path: Path) -> Any:
        model = joblib.load(path)
        logger.debug(f"XGBoost loaded ← {path}")
        return model

    def _load_lstm(self, path: Path, timeframe: str) -> Any:
        from models.architectures.lstm_model import LSTMModel

        params = get_model_params(MODEL_LSTM)
        model  = LSTMModel(timeframe=timeframe)
        model.build(input_size=params.get("input_size", 30))
        model.load()
        logger.debug(f"LSTM loaded ← {path}")
        return model

    def _load_transformer(self, path: Path, timeframe: str) -> Any:
        from models.architectures.transformer_model import TransformerModel

        model = TransformerModel(timeframe=timeframe)
        model.build(input_size=get_model_params(MODEL_TRANSFORMER).get("input_size", 30))
        model.load()
        logger.debug(f"Transformer loaded ← {path}")
        return model

    def _load_ensemble(self, timeframe: str) -> Any:
        from models.architectures.ensemble_model import EnsembleModel

        model = EnsembleModel(timeframe=timeframe)
        model.build()    # build() loads all sub-models internally
        logger.debug(f"Ensemble loaded ← timeframe={timeframe}")
        return model

    def _resolve_path(self, model_name: str, timeframe: str) -> Path:
        ext = ".joblib" if model_name == MODEL_XGBOOST else ".pt"
        return MODELS_DIR / timeframe / f"{model_name}{ext}"


# ─── Singleton ────────────────────────────────────────────────────────────────
# Use this instance across scripts and workers
registry = ModelRegistry()
