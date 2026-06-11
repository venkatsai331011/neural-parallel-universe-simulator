"""Application configuration using pydantic-settings."""
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=True)

    # App
    APP_NAME: str = "Neural Parallel Universe Simulator"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    SECRET_KEY: str = "change-me-in-production-use-openssl-rand-hex-32"

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://postgres:password@localhost:5432/npus"
    DATABASE_POOL_SIZE: int = 20
    DATABASE_MAX_OVERFLOW: int = 10

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL: int = 3600  # 1 hour

    # Celery
    CELERY_BROKER_URL: str = "redis://localhost:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/2"

    # CORS
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:3000",
        "https://neural-parallel-universe.vercel.app",
    ]

    # AWS S3
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    AWS_REGION: str = "us-east-1"
    S3_BUCKET_NAME: str = "neural-parallel-universe-models"

    # Model paths
    MODEL_REGISTRY_PATH: str = "/models"
    TEMPORAL_TRANSFORMER_PATH: str = "/models/temporal_transformer"
    CAUSAL_GNN_PATH: str = "/models/causal_gnn"
    WORLD_MODEL_PATH: str = "/models/world_model"
    COUNTERFACTUAL_ENGINE_PATH: str = "/models/counterfactual_engine"

    # Simulation
    MAX_SIMULATION_YEARS: int = 100
    DEFAULT_SIMULATION_YEARS: int = 50
    MAX_CONCURRENT_SIMULATIONS: int = 10
    SIMULATION_TIMEOUT_SECONDS: int = 300

    # Monitoring
    PROMETHEUS_PORT: int = 9090
    ENABLE_METRICS: bool = True

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"

    # Data
    WORLD_BANK_API_KEY: str = ""
    IMF_API_KEY: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
