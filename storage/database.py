from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

from app.core.config import EnvConfig
from app.core.logger import get_logger
from storage.models import Base

logger = get_logger(__name__)


class Database:
    """
    SQLAlchemy database connection manager.

    Handles:
      - Engine creation (PostgreSQL + SQLite)
      - Session management
      - Table creation
      - CRUD for predictions, signals, metrics
    """

    def __init__(self, url: str = None):
        self.url     = url or EnvConfig.DATABASE_URL
        self.engine  = None
        self.Session = None

    # ─── Connection ───────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Initialize engine + session factory + create all tables."""
        is_sqlite = self.url.startswith("sqlite")

        kwargs = {}
        if is_sqlite:
            # SQLite needs special pool settings for multi-thread use
            kwargs = {
                "connect_args": {"check_same_thread": False},
                "poolclass":    StaticPool,
            }

        self.engine = create_engine(
            self.url,
            echo=False,
            **kwargs,
        )

        self.Session = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
        )

        # Create all tables defined in storage/models.py
        Base.metadata.create_all(self.engine)
        self._migrate_schema()
        logger.info(f"Database connected -> {self._safe_url()}")

    def _migrate_schema(self) -> None:
        """Add new columns to predictions table if they don't exist."""
        try:
            with self.engine.connect() as conn:
                # SQLite specific migration for newly added columns
                if self.url.startswith("sqlite"):
                    columns = conn.execute(text("PRAGMA table_info(predictions)")).fetchall()
                    existing_cols = [col[1] for col in columns]
                    
                    new_cols = [
                        ("horizon", "VARCHAR(20)"),
                        ("actual_outcome", "VARCHAR(10)"),
                        ("actual_return", "FLOAT"),
                        ("is_correct", "INTEGER"),
                        ("resolved_at", "DATETIME")
                    ]
                    
                    for col_name, col_type in new_cols:
                        if col_name not in existing_cols:
                            conn.execute(text(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_type}"))
                            logger.info(f"Migrated DB schema: added column {col_name}")
                # For PostgreSQL, you'd check information_schema, but we'll focus on SQLite for local dev
        except Exception as e:
            logger.warning(f"Schema migration failed (this is fine if it's a fresh DB): {e}")

    def disconnect(self) -> None:
        if self.engine:
            self.engine.dispose()
            logger.info("Database disconnected")

    def ping(self) -> bool:
        """Health check — verifies DB is reachable."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            raise ConnectionError(f"Database ping failed: {e}")

    def get_session(self) -> Session:
        """Returns a new SQLAlchemy session."""
        if not self.Session:
            raise RuntimeError("Database not connected. Call connect() first.")
        return self.Session()

    # ─── Predictions CRUD ─────────────────────────────────────────────────────

    def save_prediction(self, prediction: dict) -> None:
        """Persist a prediction result to the predictions table."""
        from storage.models import Prediction

        with self.get_session() as session:
            record = Prediction(
                symbol      = prediction.get("symbol"),
                timeframe   = prediction.get("timeframe"),
                horizon     = str(prediction.get("horizon")) if prediction.get("horizon") else None,
                signal      = prediction.get("signal"),
                confidence  = prediction.get("confidence"),
                prob_up     = prediction.get("probability", {}).get("up"),
                prob_down   = prediction.get("probability", {}).get("down"),
                model_used  = prediction.get("model_used"),
                created_at  = datetime.now(timezone.utc),
            )
            session.add(record)
            session.commit()
            
            # Reattach to session to get assigned ID
            session.refresh(record)
            prediction["id"] = record.id
            
            logger.debug(
                f"Prediction saved -> "
                f"id={record.id} "
                f"symbol={record.symbol} "
                f"timeframe={record.timeframe} "
                f"signal={record.signal}"
            )

    def update_prediction_outcome(self, prediction_id: int, outcome_data: dict) -> bool:
        """Update a prediction with its actual outcome."""
        from storage.models import Prediction
        
        with self.get_session() as session:
            record = session.query(Prediction).filter(Prediction.id == prediction_id).first()
            if not record:
                return False
                
            record.actual_outcome = outcome_data.get("actual_outcome")
            record.actual_return  = outcome_data.get("actual_return")
            record.is_correct     = 1 if outcome_data.get("is_correct") else 0
            record.resolved_at    = datetime.now(timezone.utc)
            
            session.commit()
            return True

    def get_predictions(
        self,
        symbol:    Optional[str] = None,
        timeframe: Optional[str] = None,
        limit:     int = 100,
    ) -> list[dict]:
        """Fetch prediction history with optional filters."""
        from storage.models import Prediction

        with self.get_session() as session:
            query = session.query(Prediction)

            if symbol:
                query = query.filter(Prediction.symbol == symbol.upper())
            if timeframe:
                query = query.filter(Prediction.timeframe == timeframe)

            records = (
                query.order_by(Prediction.created_at.desc())
                     .limit(limit)
                     .all()
            )
            return [r.to_dict() for r in records]

    def get_latest_prediction(
        self,
        symbol:    str,
        timeframe: str,
    ) -> Optional[dict]:
        """Get the most recent prediction for a symbol + timeframe."""
        from storage.models import Prediction

        with self.get_session() as session:
            record = (
                session.query(Prediction)
                .filter(
                    Prediction.symbol    == symbol.upper(),
                    Prediction.timeframe == timeframe,
                )
                .order_by(Prediction.created_at.desc())
                .first()
            )
            return record.to_dict() if record else None

    # ─── Model Metrics CRUD ───────────────────────────────────────────────────

    def save_model_metrics(self, metrics: dict) -> None:
        """Save model training/evaluation metrics."""
        from storage.models import ModelMetric

        with self.get_session() as session:
            record = ModelMetric(
                model_name  = metrics.get("model_name"),
                timeframe   = metrics.get("timeframe"),
                accuracy    = metrics.get("accuracy"),
                precision   = metrics.get("precision"),
                recall      = metrics.get("recall"),
                f1          = metrics.get("f1"),
                auc         = metrics.get("auc"),
                train_size  = metrics.get("train_samples"),
                test_size   = metrics.get("test_samples"),
                created_at  = datetime.now(timezone.utc),
            )
            session.add(record)
            session.commit()
            logger.debug(
                f"Metrics saved -> "
                f"model={record.model_name} "
                f"timeframe={record.timeframe} "
                f"auc={record.auc}"
            )

    def get_model_metrics(
        self,
        model_name: Optional[str] = None,
        timeframe:  Optional[str] = None,
        limit:      int = 50,
    ) -> list[dict]:
        """Fetch model metric history."""
        from storage.models import ModelMetric

        with self.get_session() as session:
            query = session.query(ModelMetric)

            if model_name:
                query = query.filter(ModelMetric.model_name == model_name)
            if timeframe:
                query = query.filter(ModelMetric.timeframe == timeframe)

            records = (
                query.order_by(ModelMetric.created_at.desc())
                     .limit(limit)
                     .all()
            )
            return [r.to_dict() for r in records]

    # ─── Pipeline Runs CRUD ───────────────────────────────────────────────────

    def save_pipeline_run(self, run: dict) -> None:
        """Log a data pipeline execution."""
        from storage.models import PipelineRun

        with self.get_session() as session:
            record = PipelineRun(
                symbol      = run.get("symbol"),
                timeframe   = run.get("timeframe"),
                status      = run.get("status", "success"),
                rows_fetched = run.get("rows_fetched", 0),
                error       = run.get("error"),
                created_at  = datetime.now(timezone.utc),
            )
            session.add(record)
            session.commit()

    # ─── Private ──────────────────────────────────────────────────────────────

    def _safe_url(self) -> str:
        """Returns DB URL with password masked for logging."""
        try:
            from urllib.parse import urlparse, urlunparse
            parsed   = urlparse(self.url)
            masked   = parsed._replace(netloc=parsed.netloc.split("@")[-1])
            return urlunparse(masked)
        except Exception:
            return "***"
