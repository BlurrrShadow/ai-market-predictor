from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Column,
    Integer,
    Float,
    String,
    DateTime,
    Text,
    Index,
)
from sqlalchemy.orm import DeclarativeBase


# ─── Base ─────────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


# ─── User Table ───────────────────────────────────────────────────────────────

class User(Base):
    __tablename__ = "users"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    email         = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    plan          = Column(String(20),  default="basic", nullable=False)  # basic / pro / ultra
    is_active     = Column(Integer,     default=1, nullable=False)        # 1 | 0
    created_at    = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    def to_dict(self) -> dict:
        return {
            "id":         self.id,
            "email":      self.email,
            "plan":       self.plan,
            "is_active":  bool(self.is_active),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


# ─── Prediction Table ─────────────────────────────────────────────────────────

class Prediction(Base):
    """
    Stores every prediction made by the API.
    Used for performance tracking, backtesting, and audit trail.
    """
    __tablename__ = "predictions"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    symbol      = Column(String(20),  nullable=False, index=True)
    timeframe   = Column(String(20),  nullable=False, index=True)
    horizon     = Column(String(20),  nullable=True)        # e.g., '30m', '60m'
    signal      = Column(String(10),  nullable=False)       # UP | DOWN | HOLD
    confidence  = Column(Float,       nullable=True)
    prob_up     = Column(Float,       nullable=True)
    prob_down   = Column(Float,       nullable=True)
    model_used  = Column(String(50),  nullable=True)
    created_at  = Column(DateTime(timezone=True), nullable=False, index=True)

    # ── Outcome Tracking ──────────────────────────────────────────────────────
    actual_outcome = Column(String(10),  nullable=True)      # UP | DOWN
    actual_return  = Column(Float,       nullable=True)      # % price change
    is_correct     = Column(Integer,     nullable=True)      # 1 | 0
    resolved_at    = Column(DateTime(timezone=True), nullable=True)

    # ── Composite index for fast symbol+timeframe lookups ─────────────────────
    __table_args__ = (
        Index("ix_predictions_symbol_timeframe", "symbol", "timeframe"),
    )

    def to_dict(self) -> dict:
        return {
            "id":             self.id,
            "symbol":         self.symbol,
            "timeframe":      self.timeframe,
            "horizon":        self.horizon,
            "signal":         self.signal,
            "confidence":     self.confidence,
            "probability": {
                "up":   self.prob_up,
                "down": self.prob_down,
            },
            "model_used":     self.model_used,
            "created_at":     self.created_at.isoformat() if self.created_at else None,
            "actual_outcome": self.actual_outcome,
            "actual_return":  self.actual_return,
            "is_correct":     bool(self.is_correct) if self.is_correct is not None else None,
            "resolved_at":    self.resolved_at.isoformat() if self.resolved_at else None,
        }

    def __repr__(self) -> str:
        return (
            f"Prediction(symbol={self.symbol}, "
            f"timeframe={self.timeframe}, "
            f"signal={self.signal}, "
            f"confidence={self.confidence})"
        )


# ─── Model Metrics Table ──────────────────────────────────────────────────────

class ModelMetric(Base):
    """
    Stores model evaluation metrics after each training run.
    Used for tracking model performance over time and detecting drift.
    """
    __tablename__ = "model_metrics"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    model_name  = Column(String(50),  nullable=False, index=True)
    timeframe   = Column(String(20),  nullable=False, index=True)
    accuracy    = Column(Float,       nullable=True)
    precision   = Column(Float,       nullable=True)
    recall      = Column(Float,       nullable=True)
    f1          = Column(Float,       nullable=True)
    auc         = Column(Float,       nullable=True)
    train_size  = Column(Integer,     nullable=True)
    test_size   = Column(Integer,     nullable=True)
    created_at  = Column(DateTime(timezone=True), nullable=False, index=True)

    __table_args__ = (
        Index("ix_metrics_model_timeframe", "model_name", "timeframe"),
    )

    def to_dict(self) -> dict:
        return {
            "id":         self.id,
            "model_name": self.model_name,
            "timeframe":  self.timeframe,
            "accuracy":   self.accuracy,
            "precision":  self.precision,
            "recall":     self.recall,
            "f1":         self.f1,
            "auc":        self.auc,
            "train_size": self.train_size,
            "test_size":  self.test_size,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:
        return (
            f"ModelMetric(model={self.model_name}, "
            f"timeframe={self.timeframe}, "
            f"auc={self.auc})"
        )


# ─── Pipeline Run Table ───────────────────────────────────────────────────────

class PipelineRun(Base):
    """
    Logs every data pipeline execution.
    Used for debugging, scheduling, and monitoring data freshness.
    """
    __tablename__ = "pipeline_runs"

    id           = Column(Integer,    primary_key=True, autoincrement=True)
    symbol       = Column(String(20), nullable=False, index=True)
    timeframe    = Column(String(20), nullable=True)
    status       = Column(String(20), nullable=False)        # success | failed
    rows_fetched = Column(Integer,    nullable=True)
    error        = Column(Text,       nullable=True)
    created_at   = Column(DateTime(timezone=True), nullable=False, index=True)

    def to_dict(self) -> dict:
        return {
            "id":           self.id,
            "symbol":       self.symbol,
            "timeframe":    self.timeframe,
            "status":       self.status,
            "rows_fetched": self.rows_fetched,
            "error":        self.error,
            "created_at":   self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:
        return (
            f"PipelineRun(symbol={self.symbol}, "
            f"status={self.status}, "
            f"rows={self.rows_fetched})"
        )


# ─── Signal Table ─────────────────────────────────────────────────────────────

class Signal(Base):
    """
    Stores actionable trading signals with outcome tracking.
    Used for backtesting — actual outcome is filled in later.
    """
    __tablename__ = "signals"

    id              = Column(Integer,    primary_key=True, autoincrement=True)
    symbol          = Column(String(20), nullable=False, index=True)
    timeframe       = Column(String(20), nullable=False)
    signal          = Column(String(10), nullable=False)     # UP | DOWN | HOLD
    confidence      = Column(Float,      nullable=True)
    model_used      = Column(String(50), nullable=True)

    # Filled in after the prediction window closes
    actual_outcome  = Column(String(10), nullable=True)      # UP | DOWN
    actual_return   = Column(Float,      nullable=True)      # % price change
    was_correct     = Column(Integer,    nullable=True)      # 1 | 0

    created_at      = Column(DateTime(timezone=True), nullable=False, index=True)
    resolved_at     = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_signals_symbol_timeframe", "symbol", "timeframe"),
    )

    def to_dict(self) -> dict:
        return {
            "id":             self.id,
            "symbol":         self.symbol,
            "timeframe":      self.timeframe,
            "signal":         self.signal,
            "confidence":     self.confidence,
            "model_used":     self.model_used,
            "actual_outcome": self.actual_outcome,
            "actual_return":  self.actual_return,
            "was_correct":    bool(self.was_correct) if self.was_correct is not None else None,
            "created_at":     self.created_at.isoformat() if self.created_at else None,
            "resolved_at":    self.resolved_at.isoformat() if self.resolved_at else None,
        }

    def __repr__(self) -> str:
        return (
            f"Signal(symbol={self.symbol}, "
            f"signal={self.signal}, "
            f"correct={self.was_correct})"
        )
