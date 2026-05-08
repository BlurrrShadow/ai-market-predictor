import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict

from app.core.config import get_model_params
from app.core.logger import get_logger
from models.base.base_model import BaseModel

logger = get_logger(__name__)


class LSTMNetwork(nn.Module):
    """
    Core PyTorch LSTM architecture.
    Refactored to be simpler and more robust against noise.
    """
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super(LSTMNetwork, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 2)  # Binary classification (UP/DOWN)

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        _, (hn, _) = self.lstm(x)
        # Use last hidden state
        out = self.dropout(hn[-1])
        out = self.fc(out)
        return out


class LSTMModel(BaseModel):
    """
    LSTM wrapper for the universal market brain.
    Implements sequence-based learning for time-series prediction.
    """

    def __init__(self, timeframe: str):
        super().__init__("lstm", timeframe)
        params = get_model_params("lstm")
        self.hidden_size = params.get("hidden_size", 64)
        self.num_layers  = params.get("num_layers", 1)
        self.dropout     = params.get("dropout", 0.5)
        self.lr          = params.get("learning_rate", 0.001)
        self.wd          = params.get("weight_decay", 1e-5)
        self.epochs      = params.get("epochs", 50)
        self.batch_size  = params.get("batch_size", 64)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = None

    def build(self, input_size: int):
        self.network = LSTMNetwork(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        ).to(self.device)
        logger.info(f"LSTM network built -> input_size={input_size} hidden={self.hidden_size} device={self.device}")

    def train(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray = None, y_val: np.ndarray = None) -> dict:
        if self.network is None:
            self.build(X.shape[-1])

        # Convert to Tensors
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        train_loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Validation set
        if X_val is not None:
            X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
            y_val_tensor = torch.tensor(y_val, dtype=torch.long)
            val_dataset = torch.utils.data.TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=self.batch_size)

        # ── Calculate Class Weights for Balancing ─────────────────────────────
        y_ints = y.astype(int)
        class_counts = np.bincount(y_ints)
        total_samples = len(y)
        # weight = total / (num_classes * class_count)
        weights = torch.tensor(
            [total_samples / (2.0 * count) for count in class_counts],
            dtype=torch.float32
        ).to(self.device)
        
        logger.info(f"Dataset balance -> {dict(zip(['DOWN', 'UP'], class_counts))} | Weights: {weights.tolist()}")

        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.lr, weight_decay=self.wd)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

        best_val_loss = float('inf')
        patience_counter = 0
        early_stop_patience = 7  # Emergency Brake
        best_state = None

        logger.info(f"LSTM training started -> epochs={self.epochs} batch={self.batch_size}")

        for epoch in range(self.epochs):
            self.network.train()
            train_losses = []
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.network(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            # Validation
            self.network.eval()
            val_losses = []
            if X_val is not None:
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                        outputs = self.network(batch_X)
                        val_losses.append(criterion(outputs, batch_y).item())
                
                avg_val_loss = np.mean(val_losses)
                scheduler.step(avg_val_loss)
            else:
                avg_val_loss = 0.0

            avg_train_loss = np.mean(train_losses)
            logger.info(f"Epoch {epoch+1}/{self.epochs} -> train_loss={avg_train_loss:.4f} val_loss={avg_val_loss:.4f}")

            # Early Stopping Check
            if X_val is not None:
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.network.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= early_stop_patience:
                        logger.warning(f"Early stopping triggered! Restoring best state from epoch {epoch+1 - early_stop_patience}")
                        self.network.load_state_dict(best_state)
                        break
        
        self.is_trained = True
        return {"train_loss": avg_train_loss, "val_loss": best_val_loss}

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.network.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        
        # Ensure batch dimension
        if X_tensor.dim() == 2:
            X_tensor = X_tensor.unsqueeze(0)
            
        with torch.no_grad():
            outputs = self.network(X_tensor)
            probs = torch.softmax(outputs, dim=1)
        return probs.cpu().numpy()

    def save(self) -> Path:
        path = self.save_dir / f"{self.model_name}.pt"
        torch.save(self.network.state_dict(), path)
        self.is_trained = True
        return path

    def load(self) -> None:
        path = self.save_dir / f"{self.model_name}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        # We need to know input_size to build the network first
        # Usually metadata should store this
        metadata = self.load_metadata()
        input_size = metadata.get("input_size")
        if not input_size:
            # Emergency fallback: try to infer from metadata or use a default if possible
            # But it's better to fail if we don't know the architecture
            raise ValueError(f"Cannot load LSTM without input_size in metadata")
            
        self.build(input_size=input_size)
        self.network.load_state_dict(torch.load(path, map_location=self.device))
        self.network.to(self.device)
        self.is_trained = True
        logger.info(f"LSTM model loaded from {path}")
