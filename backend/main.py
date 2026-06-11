"""
Neural Parallel Universe Simulator — FastAPI Application Entry Point
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
import structlog
import time

from api.routes import (
    simulate,
    history,
    scenario,
    predict,
    timeline,
    explain,
    metrics,
    health,
)
from database.connection import init_db, close_db
from core.config import settings

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    logger.info("Starting Neural Parallel Universe Simulator API")
    await init_db()
    yield
    logger.info("Shutting down API")
    await close_db()


app = FastAPI(
    title="Neural Parallel Universe Simulator API",
    description="Generate counterfactual historical timelines using AI",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception", error=str(exc), path=request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "path": request.url.path},
    )


# Routers
app.include_router(health.router, prefix="/health", tags=["Health"])
app.include_router(simulate.router, prefix="/api/v1/simulate", tags=["Simulation"])
app.include_router(history.router, prefix="/api/v1/history", tags=["History"])
app.include_router(scenario.router, prefix="/api/v1/scenario", tags=["Scenarios"])
app.include_router(predict.router, prefix="/api/v1/predict", tags=["Prediction"])
app.include_router(timeline.router, prefix="/api/v1/timeline", tags=["Timeline"])
app.include_router(explain.router, prefix="/api/v1/explain", tags=["Explainability"])
app.include_router(metrics.router, prefix="/api/v1/metrics", tags=["Metrics"])


@app.get("/")
async def root():
    return {
        "name": "Neural Parallel Universe Simulator",
        "version": "1.0.0",
        "status": "operational",
        "docs": "/docs",
    }
