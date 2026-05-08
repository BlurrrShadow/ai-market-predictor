import asyncio
from celery.utils.log import get_task_logger
from workers.pipeline_worker import celery_app

logger = get_task_logger(__name__)

@celery_app.task(
    bind        = True,
    name        = "workers.prediction_worker.precompute_predictions",
    max_retries = 3,
    queue       = "default",
    time_limit  = 3600,
)
def precompute_predictions(
    self,
    timeframe: str,
) -> dict:
    """
    Runs after market close to precompute and store predictions in the DB.
    """
    logger.info(f"Starting precomputation for timeframe={timeframe}")

    try:
        from app.core.config import get_symbols
        from app.dependencies.container import get_prediction_service
        
        symbols = get_symbols()
        pred_svc = get_prediction_service()
        
        # We need an event loop to run the async service method
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
        results = []
        errors = []
        
        for symbol in symbols:
            try:
                logger.info(f"Precomputing {symbol} for {timeframe}...")
                result = loop.run_until_complete(
                    pred_svc.store_precomputed(symbol=symbol, timeframe=timeframe)
                )
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to precompute {symbol}/{timeframe}: {e}")
                errors.append({"symbol": symbol, "error": str(e)})
                
        success_count = len(results)
        logger.info(f"Precomputation complete -> success={success_count}/{len(symbols)}")
        
        return {
            "status": "success",
            "timeframe": timeframe,
            "success_count": success_count,
            "error_count": len(errors),
        }
        
    except Exception as exc:
        logger.error(f"Precomputation task failed: {exc}", exc_info=True)
        raise self.retry(exc=exc)
