from celery.utils.log import get_task_logger
from workers.pipeline_worker import celery_app

logger = get_task_logger(__name__)

@celery_app.task(
    bind        = True,
    name        = "workers.evaluation_worker.run_prediction_evaluation",
    max_retries = 2,
    queue       = "default",
    time_limit  = 3600,
)
def run_prediction_evaluation(self) -> dict:
    """
    Periodic task to:
    1. Resolve past predictions (fetch actual outcomes)
    2. Check for model drift based on rolling accuracy
    3. Trigger shadow retraining if drift detected
    """
    logger.info("Starting prediction evaluation and drift detection")
    
    try:
        from app.dependencies.container import get_database
        from app.services.evaluation_service import EvaluationService
        
        db = get_database()
        eval_service = EvaluationService(db=db)
        
        # 1. Resolve predictions
        eval_service.evaluate_unresolved_predictions()
        
        # 2. Check drift and trigger retraining
        eval_service.check_drift_and_trigger()
        
        logger.info("Evaluation complete")
        return {"status": "success"}
        
    except Exception as exc:
        logger.error(f"Evaluation task failed: {exc}", exc_info=True)
        raise self.retry(exc=exc)
