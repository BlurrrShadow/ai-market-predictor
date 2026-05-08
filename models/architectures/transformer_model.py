import math
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional

from app.core.config import get_model_params
from app.core.constants import MODEL_TRANSFORMER
from app.core.logger import get_logger
from models.base.base_model import BaseModel

logger = get_logger(__name__)


# ─── Positional Encoding ──────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    Injects position information into token embeddings.
    Standard sinusoidal encoding from "Attention Is All You Need".
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)               # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ─── PyTorch Module ───────────────────────────────────────────────────────────

class TransformerNetwork(nn.Module):
    """
    Transformer encoder for time-series binary classification.
    Input:  (batch, seq_len, input_size)
    Output: (batch, 2)  -> logits for [DOWN, UP]
    """

    def __init__(
        self,
        input_size:        int,
        d_model:           int,
        nhead:             int,
        num_encoder_layers: int,
        dim_feedforward:   int,
        dropout:           float,
    ):
        super().__init__()

        # Project input features -> d_model
        self.input_proj = nn.Linear(input_size, d_model)

        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = d_model,
            nhead           = nhead,
            dim_feedforward = dim_feedforward,
            dropout         = dropout,
            batch_first     = True,
            norm_first      = True,        # Pre-LN for training stability
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers = num_encoder_layers,
            norm       = nn.LayerNorm(d_model),
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)             # (B, seq, d_model)
        x = self.pos_encoding(x)
        x = self.encoder(x)
        x = x[:, -1, :]                    # take last token (like CLS)
        return self.classifier(x)


# ─── Model Wrapper ────────────────────────────────────────────────────────────

class TransformerModel(BaseModel):
    """
    Transformer model wrapper implementing BaseModel interface.
    Best for complex long-range temporal patterns.
    """

    def __init__(self, timeframe: str):
        super().__init__(model_name=MODEL_TRANSFORMER, timeframe=timeframe)
        self.params  = get_model_params(MODEL_TRANSFORMER)
        self.device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = None

    # ─── Interface Implementation ─────────────────────────────────────────────

    def build(self, input_size: int = None, **kwargs) -> None:
        input_size = input_size or self.params.get("input_size", 30)

        self.network = TransformerNetwork(
            input_size         = input_size,
            d_model            = self.params.get("d_model", 64),
            nhead              = self.params.get("nhead", 4),
            num_encoder_layers = self.params.get("num_encoder_layers", 2),
            dim_feedforward    = self.params.get("dim_feedforward", 256),
            dropout            = self.params.get("dropout", 0.1),
        ).to(self.device)

        total_params = sum(p.numel() for p in self.network.parameters())
        logger.info(
            f"Transformer network built -> "
            f"input_size={input_size} "
            f"d_model={self.params.get('d_model')} "
            f"params={total_params:,} "
            f"device={self.device}"
        )

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        epochs     = self.params.get("epochs", 50)
        batch_size = self.params.get("batch_size", 32)
        lr         = self.params.get("learning_rate", 0.0005)

        optimizer  = torch.optim.AdamW(
            self.network.parameters(),
            lr           = lr,
            weight_decay = 1e-4,
        )
        criterion  = nn.CrossEntropyLoss()

        # Cosine annealing with warm restarts
        scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-6
        )

        train_loader  = self._make_loader(X_train, y_train, batch_size, shuffle=True)
        best_val_loss = float("inf")
        best_weights  = None
        history       = {"train_loss": [], "val_loss": []}

        for epoch in range(epochs):
            # ── Train ─────────────────────────────────────────────────────────
            self.network.train()
            epoch_loss = 0.0

            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device).long()

                optimizer.zero_grad()
                logits = self.network(X_batch)
                loss   = criterion(logits, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()

            avg_train_loss = epoch_loss / len(train_loader)
            history["train_loss"].append(round(avg_train_loss, 4))
            scheduler.step()

            # ── Validate ──────────────────────────────────────────────────────
            if X_val is not None:
                val_loss = self._compute_val_loss(X_val, y_val, criterion, batch_size)
                history["val_loss"].append(round(val_loss, 4))

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_weights  = {
                        k: v.clone() for k, v in self.network.state_dict().items()
                    }

            if (epoch + 1) % 10 == 0:
                logger.debug(
                    f"Epoch {epoch+1}/{epochs} -> "
                    f"train_loss={avg_train_loss:.4f}"
                    + (f" val_loss={val_loss:.4f}" if X_val is not None else "")
                )

        if best_weights:
            self.network.load_state_dict(best_weights)

        self.model      = self.network
        self.is_trained = True

        metrics = {
            "final_train_loss": history["train_loss"][-1],
            "epochs_trained":   epochs,
        }
        if history["val_loss"]:
            metrics["best_val_loss"] = round(min(history["val_loss"]), 4)

        logger.info(f"Transformer training complete -> {metrics}")
        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_trained()
        logits = self._forward(X)
        return logits.argmax(dim=-1).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_trained()
        import torch.nn.functional as F
        logits = self._forward(X)
        return F.softmax(logits, dim=-1).cpu().numpy()

    def save(self) -> Path:
        path = self.get_save_path(".pt")
        torch.save(self.network.state_dict(), path)
        logger.info(f"Transformer model saved -> {path}")
        return path

    def load(self) -> None:
        path = self.get_save_path(".pt")
        if not path.exists():
            raise FileNotFoundError(f"No saved Transformer model at {path}")
        state_dict = torch.load(path, map_location=self.device)
        self.network.load_state_dict(state_dict)
        self.network.eval()
        self.model      = self.network
        self.is_trained = True
        logger.info(f"Transformer model loaded -> {path}")

    # ─── Private ──────────────────────────────────────────────────────────────

    def _forward(self, X: np.ndarray) -> torch.Tensor:
        self.network.eval()
        x = torch.tensor(X, dtype=torch.float32)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        with torch.no_grad():
            return self.network(x.to(self.device))

    def _make_loader(self, X, y, batch_size, shuffle=False):
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    def _compute_val_loss(self, X_val, y_val, criterion, batch_size) -> float:
        self.network.eval()
        loader = self._make_loader(X_val, y_val, batch_size)
        total  = 0.0
        with torch.no_grad():
            for X_batch, y_batch in loader:
                logits = self.network(X_batch.to(self.device))
                loss   = criterion(logits, y_batch.to(self.device).long())
                total += loss.item()
        return total / len(loader)

    def _check_trained(self):
        if not self.is_trained or self.network is None:
            raise RuntimeError("Transformer model is not trained. Call train() first.")
