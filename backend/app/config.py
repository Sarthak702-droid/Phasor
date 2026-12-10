from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file="../.env.example",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_ENV: str = "development"
    APP_NAME: str = "PHASOR GridPulse DT"
    API_V1_PREFIX: str = "/api/v1"

    DATABASE_URL: str = "postgresql+asyncpg://phasor:phasor_secret@localhost:5444/phasor_db"
    DATABASE_SYNC_URL: str = "postgresql+psycopg://phasor:phasor_secret@localhost:5444/phasor_db"
    REDIS_URL: str = "redis://localhost:6389/0"

    MODEL_ARTIFACT_DIR: str = "./artifacts/models"
    UPLOAD_PHOTO_DIR: str = "./artifacts/photos"
    AUTH_TOKEN_SECRET: str = "phasor-discom-hmac-secret-2026"
    DEFAULT_AVOIDED_COST_INR: float = 280000.0
    IOT_OFFLINE_THRESHOLD_SECONDS: int = 900
    IOT_RATE_LIMIT_PER_MIN: int = 120
    CACHE_QUEUE_TTL_SECONDS: int = 300


@lru_cache
def get_settings() -> Settings:
    return Settings()
