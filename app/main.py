from contextlib import asynccontextmanager


from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import ORJSONResponse, FileResponse
import os
from pathlib import Path


from app.core.config import get_api_config, EnvConfig
from app.core.constants import API_PREFIX, HEALTH_ROUTE, ROOT_DIR
from app.core.logger import get_logger
from app.dependencies.container import get_database, get_cache
from app.routes import health, prediction, admin


logger = get_logger(__name__)



# ─── Lifespan ─────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup + shutdown logic.
    Runs once when app starts and once when it stops.
    """
    # ── Startup ───────────────────────────────────────────────────────────────
    logger.info("=" * 50)
    logger.info("  Predox AI Market Predictor API — Starting up")
    logger.info(f"  Environment : {EnvConfig.ENVIRONMENT}")
    logger.info(f"  API Prefix  : {API_PREFIX}")
    logger.info("=" * 50)

    # ✅ Store references at startup so shutdown can reuse them
    db    = None
    cache = None

    # Connect database
    try:
        db = get_database()
        logger.info("Database connected")
    except Exception as e:
        logger.error(f"Database connection failed: {e}")

    # Connect cache
    try:
        cache = get_cache()
        logger.info("Cache connected")
    except Exception as e:
        logger.warning(f"Cache connection failed (non-critical): {e}")

    # Ensure all directories exist
    try:
        from app.core.constants import (
            LOGS_DIR,
            RAW_DATA_DIR,
            PROCESSED_DATA_DIR,
            FEATURES_DATA_DIR,
            DATASETS_DATA_DIR,
            MODELS_DIR,
            TIMEFRAMES,
        )
        for d in [
            LOGS_DIR,
            RAW_DATA_DIR,
            PROCESSED_DATA_DIR,
            FEATURES_DATA_DIR,
            DATASETS_DATA_DIR,
        ]:
            d.mkdir(parents=True, exist_ok=True)

        for tf in TIMEFRAMES:
            (MODELS_DIR / tf).mkdir(parents=True, exist_ok=True)

        logger.info("Directories verified")
    except Exception as e:
        logger.warning(f"Directory setup failed: {e}")

    logger.info("API ready to serve requests")
    logger.info("=" * 50)

    yield   # ← app runs here

    # ── Shutdown ──────────────────────────────────────────────────────────────
    logger.info("=" * 50)
    logger.info("  AI Market Predictor API — Shutting down")

    if db:
        try:
            db.disconnect()
            logger.info("Database disconnected")
        except Exception:
            pass

    if cache:
        try:
            cache.close()
            logger.info("Cache disconnected")
        except Exception:
            pass

    logger.info("Shutdown complete")
    logger.info("=" * 50)



# ─── App Factory ──────────────────────────────────────────────────────────────


def create_app() -> FastAPI:
    cfg     = get_api_config()
    app_cfg = cfg.get("app", {})

    app = FastAPI(
        title          = app_cfg.get("title",       "AI Market Predictor"),
        version        = app_cfg.get("version",     "1.0.0"),
        description    = app_cfg.get("description", "Predicts market direction using ML"),
        debug          = app_cfg.get("debug",        False),
        lifespan       = lifespan,
        default_response_class = ORJSONResponse,
        docs_url       = "/docs",
        redoc_url      = "/redoc",
        openapi_url    = "/openapi.json",
    )

    _register_middleware(app, cfg)
    _register_routes(app)
    _register_exception_handlers(app)

    return app



# ─── Middleware ───────────────────────────────────────────────────────────────


def _register_middleware(app: FastAPI, cfg: dict) -> None:
    cors_cfg = cfg.get("cors", {})

    app.add_middleware(
        CORSMiddleware,
        allow_origins     = cors_cfg.get("allow_origins", ["*"]),
        allow_credentials = True,
        allow_methods     = cors_cfg.get("allow_methods", ["GET", "POST"]),
        allow_headers     = cors_cfg.get("allow_headers", ["*"]),
    )

    app.add_middleware(GZipMiddleware, minimum_size=1000)

    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    import time

    class LoggingMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            start    = time.time()
            response = await call_next(request)
            duration = round((time.time() - start) * 1000, 2)
            logger.info(
                f"{request.method} {request.url.path} "
                f"-> {response.status_code} "
                f"[{duration}ms]"
            )
            return response

    app.add_middleware(LoggingMiddleware)



# ─── Routes ───────────────────────────────────────────────────────────────────


def _register_routes(app: FastAPI) -> None:
    from app.routes import auth
    
    app.include_router(health.router)

    app.include_router(
        auth.router,
        prefix = f"{API_PREFIX}/auth",
        tags   = ["Authentication"]
    )

    app.include_router(
        prediction.router,
        prefix = API_PREFIX,
    )

    app.include_router(
        admin.router,
        prefix = API_PREFIX,
    )

    # ─── Frontend Serving ─────────────────────────────────────────────────────
    
    # Try to serve built frontend if it exists
    frontend_dist = ROOT_DIR / "frontend" / "dist"
    
    @app.get("/", include_in_schema=False)
    async def root():
        if (frontend_dist / "index.html").exists():
            return FileResponse(frontend_dist / "index.html")
        
        # Fallback to old static or info JSON
        static_file = Path(__file__).parent / "static" / "index.html"
        if static_file.exists():
            return FileResponse(static_file)
            
        return {
            "name":    "AI Market Predictor",
            "version": "1.0.0",
            "docs":    "/docs",
            "health":  "/health",
            "frontend_status": "Build frontend (npm run build) to serve it here"
        }

    # Mount static assets from frontend/dist/assets if built
    from fastapi.staticfiles import StaticFiles
    if (frontend_dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(frontend_dist / "assets")), name="assets")
    elif (Path(__file__).parent / "static").exists():
        app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")

    @app.get("/test", include_in_schema=False)
    async def test_route():
        static_file = Path(__file__).parent / "static" / "test.html"
        return FileResponse(static_file)



# ─── Exception Handlers ───────────────────────────────────────────────────────


def _register_exception_handlers(app: FastAPI) -> None:
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from fastapi.exceptions import RequestValidationError
    from starlette.exceptions import HTTPException as StarletteHTTPException

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc):
        logger.warning(f"HTTP {exc.status_code} -> {request.url.path}: {exc.detail}")
        return JSONResponse(
            status_code = exc.status_code,
            content     = {
                "error":  exc.detail,
                "status": exc.status_code,
                "path":   str(request.url.path),
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc):
        errors = [
            {
                "field":   " -> ".join(str(loc) for loc in err["loc"]),
                "message": err["msg"],
                "type":    err["type"],
            }
            for err in exc.errors()
        ]
        logger.warning(f"Validation error -> {request.url.path}: {errors}")
        return JSONResponse(
            status_code = 422,
            content     = {
                "error":   "Validation failed",
                "details": errors,
                "path":    str(request.url.path),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc):
        logger.error(
            f"Unhandled exception -> {request.url.path}: {exc}",
            exc_info=True,
        )
        return JSONResponse(
            status_code = 500,
            content     = {
                "error":  "Internal server error",
                "status": 500,
                "path":   str(request.url.path),
            },
        )



# ─── Entry Point ──────────────────────────────────────────────────────────────


app = create_app()


if __name__ == "__main__":
    import uvicorn
    from app.core.config import get_server_config

    server_cfg = get_server_config()

    uvicorn.run(
        "app.main:app",
        host    = server_cfg.get("host",    "0.0.0.0"),
        port    = server_cfg.get("port",    8000),
        reload  = server_cfg.get("reload",  False),
        workers = server_cfg.get("workers", 4),
        loop    = "auto",
        http    = "auto",
    )
