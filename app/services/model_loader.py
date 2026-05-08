import joblib
import torch
from pathlib import Path
from typing import Any

from app.core.config import get_model_for_timeframe, get_model_params
from app.core.constants import MODELS_DIR, MODELS_V2_DIR, MODEL_XGBOOST, MODEL_LSTM, MODEL_TRANSFORMER
from app.core.logger import get_logger

logger = get_logger(__name__)


class ModelLoader:
    """
    Loads the correct saved model for a given timeframe.
    Handles XGBoost (joblib) and LSTM/Transformer (PyTorch) formats.
    Supports versioning by checking v2 directory first.
    """

    def __init__(self):
        self._cache: dict = {}

    def load(self, timeframe: str) -> tuple[Any, str]:
        if timeframe in self._cache:
            logger.debug(f"Model cache hit for timeframe: {timeframe}")
            return self._cache[timeframe]

        model_name = get_model_for_timeframe(timeframe)
        model_path = self._resolve_path(timeframe, model_name)

        if not model_path.exists():
            # Fallback to standard MODELS_DIR if v2 not found
            fallback_path = MODELS_DIR / timeframe / f"{model_name}{self._get_ext(model_name)}"
            if fallback_path.exists():
                model_path = fallback_path
            else:
                raise FileNotFoundError(
                    f"No saved model found at {model_path} or {fallback_path}. "
                    f"Run training first: python models/training/train.py --timeframe {timeframe}"
                )

        logger.info(f"Loading model -> timeframe={timeframe} model={model_name} path={model_path}")

        if model_name == MODEL_XGBOOST:
            model = self._load_xgboost(model_path)
        elif model_name in (MODEL_LSTM, MODEL_TRANSFORMER):
            model = self._load_torch(model_path, model_name, timeframe)
        else:
            raise ValueError(f"Unsupported model type: {model_name}")

        self._cache[timeframe] = (model, model_name)
        return model, model_name

    def invalidate(self, timeframe: str = None):
        if timeframe:
            self._cache.pop(timeframe, None)
            logger.info(f"Model cache cleared for timeframe: {timeframe}")
        else:
            self._cache.clear()
            logger.info("Full model cache cleared")

    # ─── Private Loaders ──────────────────────────────────────────────────────

    def _load_xgboost(self, path: Path) -> Any:
        try:
            model = joblib.load(path)
            # Try to load associated scaler
            scaler_path = path.parent / f"{MODEL_XGBOOST}_scaler.joblib"
            if scaler_path.exists():
                model.scaler = joblib.load(scaler_path)
                logger.debug(f"XGBoost scaler loaded from {scaler_path}")
            
            logger.debug(f"XGBoost model loaded from {path}")
            return model
        except Exception as e:
            raise RuntimeError(f"Failed to load XGBoost model: {e}")

    def _load_torch(self, path: Path, model_name: str, timeframe: str) -> Any:
        try:
            import json
            metadata_path = path.parent / f"{model_name}_metadata.json"
            input_size = 30 # fallback
            
            if metadata_path.exists():
                with open(metadata_path, "r") as f:
                    meta = json.load(f)
                    input_size = meta.get("train_metrics", {}).get("input_size") or meta.get("input_size", 30)
            
            if model_name == MODEL_LSTM:
                from models.architectures.lstm_model import LSTMModel
                model = LSTMModel(timeframe=timeframe)
                model.build(input_size=input_size)

            elif model_name == MODEL_TRANSFORMER:
                from models.architectures.transformer_model import TransformerModel
                model = TransformerModel(timeframe=timeframe)
                model.build(input_size=input_size)

            # Try to load associated scaler
            scaler_path = path.parent / f"{model_name}_scaler.joblib"
            if scaler_path.exists():
                model.scaler = joblib.load(scaler_path)
                logger.debug(f"{model_name} scaler loaded from {scaler_path}")

            state_dict = torch.load(path, map_location="cpu")
            model.network.load_state_dict(state_dict)
            model.network.eval()
            model.is_trained = True
            logger.debug(f"PyTorch model loaded from {path} with input_size={input_size}")
            return model

        except Exception as e:
            raise RuntimeError(f"Failed to load PyTorch model: {e}")

    def _get_ext(self, model_name: str) -> str:
        return ".joblib" if model_name == MODEL_XGBOOST else ".pt"

    def _resolve_path(self, timeframe: str, model_name: str) -> Path:
        ext = self._get_ext(model_name)
        # Prefer V2 directory
        v2_path = MODELS_V2_DIR / timeframe / f"{model_name}{ext}"
        return v2_path
