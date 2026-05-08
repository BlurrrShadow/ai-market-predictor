from fastapi import APIRouter, HTTPException, Query, Depends
from pydantic import BaseModel, field_validator
from typing import Optional
from datetime import datetime, timezone

from app.core.constants import (
    TIMEFRAMES,
    KEY_SYMBOL,
    KEY_TIMEFRAME,
    KEY_SIGNAL,
    KEY_CONFIDENCE,
    KEY_PROBABILITY,
    KEY_MODEL_USED,
    KEY_TIMESTAMP,
)
from app.core.logger import get_logger
from app.dependencies.container import CacheDep, PredSvcDep
from app.routes.auth import get_current_user
from storage.models import User

logger = get_logger(__name__)

# ─── Plan Enforcement ─────────────────────────────────────────────────────────

def enforce_plan_access(user: User, timeframe: str):
    plan = user.plan.lower()
    
    if plan == "basic":
        if timeframe not in ["today", "day"]:
            raise HTTPException(status_code=403, detail="Basic plan only allows 'day' timeframe. Please upgrade to Pro or Ultra.")
    elif plan == "pro":
        if timeframe not in ["today", "day", "weekly", "week", "monthly", "month"]:
            raise HTTPException(status_code=403, detail="Pro plan does not allow intraday predictions. Please upgrade to Ultra.")
    elif plan == "ultra":
        pass # All access
    else:
        raise HTTPException(status_code=403, detail="Invalid user plan.")

router = APIRouter()


# ─── Request / Response Schemas ───────────────────────────────────────────────

class PredictRequest(BaseModel):
    symbol:        str
    timeframe:     str  = "today"
    horizon:       Optional[int] = None
    force_refresh: bool = False

    @field_validator("symbol")
    @classmethod
    def symbol_must_not_be_empty(cls, v: str) -> str:
        v = v.strip().upper()
        if not v:
            raise ValueError("symbol cannot be empty")
        return v

    @field_validator("timeframe")
    @classmethod
    def timeframe_must_be_valid(cls, v: str) -> str:
        v = v.strip().lower()
        valid = TIMEFRAMES + ["intraday"]
        if v not in valid:
            raise ValueError(f"timeframe must be one of {valid}")
        return v


class ProbabilitySchema(BaseModel):
    up:   float
    down: float


class PredictResponse(BaseModel):
    symbol:          str
    timeframe:       str
    horizon:         Optional[str] = None
    horizon_minutes: Optional[int] = None
    signal:          str        # UP | DOWN | HOLD
    confidence:      float      # 0.0 – 1.0
    probability:     ProbabilitySchema
    model_used:      str
    source:          Optional[str] = None
    timestamp:       str


# ─── Full Prediction Schemas ──────────────────────────────────────────────────

class FullPredictRequest(BaseModel):
    symbol:        str
    force_refresh: bool = False

    @field_validator("symbol")
    @classmethod
    def symbol_must_not_be_empty(cls, v: str) -> str:
        v = v.strip().upper()
        if not v:
            raise ValueError("symbol cannot be empty")
        return v


class TimeframePrediction(BaseModel):
    direction:  str    # UP | DOWN | HOLD
    confidence: int    # 0-100


class FullPredictResponse(BaseModel):
    symbol:              str
    predictions:         dict[str, TimeframePrediction]
    sector_alignment:    int       # 0-100
    timeframe_agreement: int       # 0-100
    alignment_score:     int       # 0-100
    final_signal:        str       # BUY | HOLD | AVOID
    timestamp:           str


# ─── Endpoints ────────────────────────────────────────────────────────────────

@router.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Prediction"],
    summary="Predict market direction",
    description="Returns UP / DOWN / HOLD signal for a symbol over a given timeframe.",
)
async def predict(
    body:     PredictRequest,
    pred_svc: PredSvcDep,
    cache:    CacheDep,
    current_user: User = Depends(get_current_user),
):
    logger.info(
        f"POST /predict -> symbol={body.symbol} "
        f"timeframe={body.timeframe} horizon={body.horizon} "
        f"user={current_user.email} plan={current_user.plan}"
    )

    enforce_plan_access(current_user, body.timeframe)

    try:
        result = await pred_svc.predict_hybrid(
            symbol        = body.symbol,
            timeframe     = body.timeframe,
            horizon       = body.horizon,
            force_refresh = body.force_refresh,
        )
        return PredictResponse(
            symbol          = result.get(KEY_SYMBOL, body.symbol),
            timeframe       = result.get(KEY_TIMEFRAME, body.timeframe),
            horizon         = result.get("horizon"),
            horizon_minutes = result.get("horizon_minutes"),
            signal          = result.get(KEY_SIGNAL, "HOLD"),
            confidence      = result.get(KEY_CONFIDENCE, 0.5),
            probability     = ProbabilitySchema(**result.get(KEY_PROBABILITY, {"up":0.5, "down":0.5})),
            model_used      = result.get(KEY_MODEL_USED, "unknown"),
            source          = result.get("source"),
            timestamp       = result.get(KEY_TIMESTAMP, datetime.now(timezone.utc).isoformat()),
        )

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Model not found: {e}")
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal prediction error")


@router.get(
    "/predict",
    response_model=PredictResponse,
    tags=["Prediction"],
    summary="Predict market direction (GET)",
    description="GET version of /predict -- useful for quick browser/curl testing.",
)
async def predict_get(
    symbol:        str  = Query(..., description="Ticker e.g. AAPL, TSLA, ^NSEI"),
    timeframe:     str  = Query("today", description=f"One of {TIMEFRAMES} or 'intraday'"),
    horizon:       Optional[int] = Query(None, description="Intraday horizon in minutes (e.g., 10, 30, 60)"),
    force_refresh: bool = Query(False, description="Bypass cache if true"),
    pred_svc:      PredSvcDep = None,
    cache:         CacheDep   = None,
    current_user:  User       = Depends(get_current_user),
):
    body = PredictRequest(
        symbol        = symbol,
        timeframe     = timeframe,
        horizon       = horizon,
        force_refresh = force_refresh,
    )
    return await predict(body, pred_svc, cache, current_user)


# ─── Full Prediction (Multi-Timeframe + Alignment) ───────────────────────────

@router.post(
    "/predict/full",
    response_model=FullPredictResponse,
    tags=["Prediction"],
    summary="Full multi-timeframe prediction with alignment",
    description=(
        "Runs predictions across day/week/month timeframes, computes "
        "alignment score with sector and timeframe agreement, and returns "
        "a final actionable signal: BUY / HOLD / AVOID."
    ),
)
async def predict_full(
    body:     FullPredictRequest,
    pred_svc: PredSvcDep,
    cache:    CacheDep,
    current_user: User = Depends(get_current_user),
):
    # Full predict needs pro or ultra
    if current_user.plan.lower() == "basic":
        raise HTTPException(status_code=403, detail="Basic plan only allows 'day' predictions. Please upgrade to Pro to view full multi-timeframe dashboard.")

    logger.info(f"POST /predict/full -> symbol={body.symbol}")

    try:
        result = await pred_svc.predict_full(
            symbol=body.symbol,
            force_refresh=body.force_refresh,
        )

        # Convert predictions dict to Pydantic models
        predictions = {}
        for tf_label, pred_data in result.get("predictions", {}).items():
            predictions[tf_label] = TimeframePrediction(
                direction=pred_data["direction"],
                confidence=pred_data["confidence"],
            )

        return FullPredictResponse(
            symbol=result["symbol"],
            predictions=predictions,
            sector_alignment=result["sector_alignment"],
            timeframe_agreement=result["timeframe_agreement"],
            alignment_score=result["alignment_score"],
            final_signal=result["final_signal"],
            timestamp=result["timestamp"],
        )

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Model not found: {e}")
    except Exception as e:
        logger.error(f"Full prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal prediction error")


@router.get(
    "/predict/full",
    response_model=FullPredictResponse,
    tags=["Prediction"],
    summary="Full prediction (GET)",
    description="GET version of /predict/full -- useful for browser/curl testing.",
)
async def predict_full_get(
    symbol:        str  = Query(..., description="Ticker e.g. RELIANCE.NS, AAPL"),
    force_refresh: bool = Query(False, description="Bypass cache if true"),
    pred_svc:      PredSvcDep = None,
    cache:         CacheDep   = None,
    current_user:  User       = Depends(get_current_user),
):
    body = FullPredictRequest(
        symbol=symbol,
        force_refresh=force_refresh,
    )
    return await predict_full(body, pred_svc, cache, current_user)


# ─── Batch & Utility Endpoints ───────────────────────────────────────────────

@router.get(
    "/predict/batch",
    tags=["Prediction"],
    summary="Batch predict multiple symbols",
    description="Returns predictions for up to 20 symbols in one request.",
)
async def predict_batch(
    symbols:   str  = Query(..., description="Comma-separated e.g. AAPL,TSLA,MSFT"),
    timeframe: str  = Query("today", description=f"One of {TIMEFRAMES} or 'intraday'"),
    horizon:   Optional[int] = Query(None, description="Intraday horizon in minutes (e.g., 10, 30, 60)"),
    pred_svc:  PredSvcDep = None,
    cache:     CacheDep   = None,
    current_user: User    = Depends(get_current_user),
):
    enforce_plan_access(current_user, timeframe)
    
    symbol_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]

    if not symbol_list:
        raise HTTPException(status_code=422, detail="No valid symbols provided")

    if len(symbol_list) > 20:
        raise HTTPException(status_code=422, detail="Max 20 symbols per batch request")

    # Validate timeframe early
    valid_timeframes = TIMEFRAMES + ["intraday"]
    if timeframe not in valid_timeframes:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid timeframe. Must be one of {valid_timeframes}"
        )

    results = []
    errors  = []

    for symbol in symbol_list:
        try:
            result = await pred_svc.predict_hybrid(
                symbol        = symbol,
                timeframe     = timeframe,
                horizon       = horizon,
                force_refresh = False,
            )
            results.append(PredictResponse(
                symbol          = result.get(KEY_SYMBOL, symbol),
                timeframe       = result.get(KEY_TIMEFRAME, timeframe),
                horizon         = result.get("horizon"),
                horizon_minutes = result.get("horizon_minutes"),
                signal          = result.get(KEY_SIGNAL, "HOLD"),
                confidence      = result.get(KEY_CONFIDENCE, 0.5),
                probability     = ProbabilitySchema(**result.get(KEY_PROBABILITY, {"up":0.5, "down":0.5})),
                model_used      = result.get(KEY_MODEL_USED, "unknown"),
                source          = result.get("source"),
                timestamp       = result.get(KEY_TIMESTAMP, datetime.now(timezone.utc).isoformat()),
            ))
        except Exception as e:
            logger.warning(f"Batch prediction failed for {symbol}: {e}")
            errors.append({"symbol": symbol, "error": str(e)})

    return {
        "timeframe": timeframe,
        "count":     len(results),
        "results":   [r.model_dump() for r in results],
        "errors":    errors,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get(
    "/predict/batch/full",
    tags=["Prediction"],
    summary="Batch full prediction for multiple symbols",
    description="Returns full multi-timeframe predictions with alignment for up to 10 symbols.",
)
async def predict_batch_full(
    symbols:       str  = Query(..., description="Comma-separated e.g. RELIANCE.NS,TCS.NS"),
    force_refresh: bool = Query(False, description="Bypass cache if true"),
    pred_svc:      PredSvcDep = None,
    cache:         CacheDep   = None,
    current_user:  User       = Depends(get_current_user),
):
    if current_user.plan.lower() == "basic":
        raise HTTPException(status_code=403, detail="Basic plan only allows 'day' predictions. Please upgrade to Pro to view full multi-timeframe dashboard.")

    symbol_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]

    if not symbol_list:
        raise HTTPException(status_code=422, detail="No valid symbols provided")

    if len(symbol_list) > 10:
        raise HTTPException(status_code=422, detail="Max 10 symbols per batch full request")

    results = []
    errors  = []

    for symbol in symbol_list:
        try:
            result = await pred_svc.predict_full(
                symbol=symbol,
                force_refresh=force_refresh,
            )
            results.append(result)
        except Exception as e:
            logger.warning(f"Batch full prediction failed for {symbol}: {e}")
            errors.append({"symbol": symbol, "error": str(e)})

    return {
        "count":     len(results),
        "results":   results,
        "errors":    errors,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get(
    "/predict/timeframes",
    tags=["Prediction"],
    summary="List available timeframes",
)
async def list_timeframes():
    """Returns all supported prediction timeframes."""
    from app.core.constants import TIMEFRAME_LABEL_MAP
    return {
        "timeframes": [
            {"value": tf, "label": TIMEFRAME_LABEL_MAP.get(tf, tf)}
            for tf in TIMEFRAMES
        ]
    }

