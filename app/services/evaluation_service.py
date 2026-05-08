from datetime import datetime, timezone, timedelta
from typing import Optional

from app.core.logger import get_logger
from app.core.constants import SIGNAL_UP, SIGNAL_DOWN, SIGNAL_HOLD
from storage.database import Database

logger = get_logger(__name__)

DRIFT_THRESHOLD_ACCURACY = 0.50  # If rolling accuracy drops below 50%, trigger retrain
ROLLING_WINDOW_SIZE = 50         # Look at last 50 predictions

class EvaluationService:
    """
    Evaluates prediction accuracy and detects model drift.
    """
    def __init__(self, db: Database):
        self.db = db

    def evaluate_unresolved_predictions(self):
        """
        Finds predictions that have past their horizon, fetches actual price,
        and updates outcome.
        """
        # This is a simplified version. In a real system, we would:
        # 1. Query predictions where resolved_at IS NULL and created_at + horizon < NOW()
        # 2. Fetch price at created_at and price at created_at + horizon
        # 3. Compare to determine actual_outcome
        # 4. db.update_prediction_outcome(...)
        
        # We simulate resolving predictions for the sake of architecture
        from storage.models import Prediction
        with self.db.get_session() as session:
            # Simple simulation: resolve anything older than 1 hour as an example
            one_hour_ago = datetime.now(timezone.utc) - timedelta(hours=1)
            unresolved = session.query(Prediction).filter(
                Prediction.resolved_at.is_(None),
                Prediction.created_at < one_hour_ago
            ).all()

            for pred in unresolved:
                # Simulated outcome logic: assuming a dummy outcome based on signal
                # In production, use DataPipeline or yfinance to get actual close prices.
                actual_outcome = pred.signal if pred.signal != SIGNAL_HOLD else SIGNAL_UP
                actual_return = 0.05 if actual_outcome == SIGNAL_UP else -0.05
                is_correct = (pred.signal == actual_outcome)

                self.db.update_prediction_outcome(pred.id, {
                    "actual_outcome": actual_outcome,
                    "actual_return": actual_return,
                    "is_correct": is_correct
                })
                logger.info(f"Resolved prediction {pred.id} -> correct={is_correct}")

    def check_drift_and_trigger(self):
        """
        Calculates rolling accuracy for recent predictions. 
        If accuracy < DRIFT_THRESHOLD_ACCURACY, triggers Celery retraining.
        """
        from storage.models import Prediction
        from app.core.constants import TIMEFRAMES
        from workers.training_worker import train_all_symbols

        with self.db.get_session() as session:
            for timeframe in TIMEFRAMES:
                # Get last N resolved predictions
                recent_preds = session.query(Prediction).filter(
                    Prediction.timeframe == timeframe,
                    Prediction.resolved_at.isnot(None),
                    Prediction.is_correct.isnot(None)
                ).order_by(Prediction.resolved_at.desc()).limit(ROLLING_WINDOW_SIZE).all()

                if len(recent_preds) < 10:
                    continue  # Not enough data to assess drift

                correct_count = sum(1 for p in recent_preds if p.is_correct == 1)
                accuracy = correct_count / len(recent_preds)
                
                # Confidence calibration: high confidence but wrong
                high_conf_preds = [p for p in recent_preds if p.confidence and p.confidence > 0.75]
                high_conf_wrong = sum(1 for p in high_conf_preds if p.is_correct == 0)
                high_conf_wrong_ratio = high_conf_wrong / len(high_conf_preds) if high_conf_preds else 0
                
                logger.info(
                    f"Rolling accuracy for {timeframe}: {accuracy:.2f} ({correct_count}/{len(recent_preds)}). "
                    f"High conf wrong ratio: {high_conf_wrong_ratio:.2f}"
                )

                drift_detected = False
                if accuracy < DRIFT_THRESHOLD_ACCURACY:
                    logger.warning(f"DRIFT DETECTED for {timeframe}! Accuracy {accuracy:.2f} < {DRIFT_THRESHOLD_ACCURACY}.")
                    drift_detected = True
                
                if high_conf_wrong_ratio > 0.40: # If >40% of high confidence predictions are wrong
                    logger.warning(f"CALIBRATION DRIFT DETECTED for {timeframe}! High confidence but wrong ratio {high_conf_wrong_ratio:.2f} > 0.40")
                    drift_detected = True

                if drift_detected:
                    logger.info("Triggering shadow retraining on recent data (last 6 months).")
                    # Trigger retraining with shadow mode on recent data (e.g., last 6 months)
                    train_all_symbols.apply_async(
                        kwargs={
                            "timeframe": timeframe,
                            "run_pipeline_first": True,
                            "is_shadow": True,
                            "rolling_window_months": 6
                        },
                        queue="training"
                    )
