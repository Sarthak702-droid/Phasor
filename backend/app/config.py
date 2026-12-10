import logging
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Secrets that were ever published in this (public) repository; never accepted as a real signing key.
_PUBLIC_SECRETS = {"phasor-discom-hmac-secret-2026", "change-me"}
_DEV_ENVS = {"development", "dev", "local", "test"}


class Settings(BaseSettings):
    # .env.example is the committed template; a git-ignored .env (real secrets) overrides it.
    model_config = SettingsConfigDict(
        env_file=(_REPO_ROOT / ".env.example", _REPO_ROOT / ".env"),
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
    # HMAC signing key for human + IoT tokens. Required (>= 32 chars) outside development.
    AUTH_TOKEN_SECRET: str = ""
    # Comma-separated browser origins allowed by CORS (Bearer-token auth, so no credentials mode).
    CORS_ALLOW_ORIGINS: str = "http://localhost:5173,http://localhost:3000"
    DEFAULT_AVOIDED_COST_INR: float = 280000.0
    IOT_OFFLINE_THRESHOLD_SECONDS: int = 900
    IOT_RATE_LIMIT_PER_MIN: int = 120
    CACHE_QUEUE_TTL_SECONDS: int = 300

    # --- AI / ML / DL / Agentic layer ---
    DATA_DIR: str = "../data"
    # Stage-2 NLP + SOP RAG embedder. Use "ai4bharat/IndicBERTv2-MLM-only" for Indic-heavy notes.
    NLP_EMBED_MODEL: str = "BAAI/bge-small-en-v1.5"
    NLP_EMBED_ENABLED: bool = True
    RISK_TRAINING_FLEET_SIZE: int = 3000
    RISK_RETRAIN_INTERVAL_DAYS: int = 7
    PRIORITY_QUEUE_KEY: str = "phasor:priority_queue"
    AGENT_TRIAGE_RISK_THRESHOLD: float = 75.0
    # Local open-source LLM (Ollama native API) or any OpenAI-compatible endpoint.
    LLM_PROVIDER: str = "ollama"  # "ollama" | "openai" | "none"
    LLM_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "qwen2.5:3b-instruct"
    LLM_API_KEY: str = ""
    LLM_TIMEOUT_SECONDS: float = 90.0
    OPEN_METEO_FORECAST_URL: str = "https://api.open-meteo.com/v1/forecast"
    WEATHER_TIMEOUT_SECONDS: float = 8.0


    @model_validator(mode="after")
    def _require_strong_token_secret(self) -> "Settings":
        weak = len(self.AUTH_TOKEN_SECRET) < 32 or self.AUTH_TOKEN_SECRET in _PUBLIC_SECRETS
        if not weak:
            return self
        if self.APP_ENV.lower() not in _DEV_ENVS:
            raise ValueError("AUTH_TOKEN_SECRET must be set to >= 32 random characters when APP_ENV is not development")
        # Development only: ephemeral per-process key (tokens stop validating on restart).
        self.AUTH_TOKEN_SECRET = secrets.token_urlsafe(48)
        logging.getLogger(__name__).warning("AUTH_TOKEN_SECRET not set; using an ephemeral development key")
        return self

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.CORS_ALLOW_ORIGINS.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.APP_ENV.lower() not in _DEV_ENVS


@lru_cache
def get_settings() -> Settings:
    return Settings()


BACKEND_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(raw: str) -> Path:
    """Resolve a settings path relative to the backend root (CWD-independent)."""
    p = Path(raw)
    return p if p.is_absolute() else (BACKEND_ROOT / p).resolve()
