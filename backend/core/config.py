"""
Studvisor v2.0 — Centralized configuration using pydantic-settings.
Single source of truth for all environment variables.
"""
from functools import lru_cache
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── App ──────────────────────────────────────────────────────────────
    APP_NAME: str = "Studvisor"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = False
    DEMO_LOGIN: bool = False  # test-only admin/admin sign-in, this computer only

    # ── Public demo ──────────────────────────────────────────────────────
    PUBLIC_DEMO: bool = False  # one-click sign-in to sample data, which is erased on a schedule
    DEMO_RESET_HOURS: int = 6
    ALLOW_REGISTRATION: bool = False

    # ── Database ─────────────────────────────────────────────────────────
    DATABASE_URL: str = "sqlite:///./studvisor.db"
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 5
    DB_ECHO: bool = False

    # ── Auth ─────────────────────────────────────────────────────────────
    SECRET_KEY: str = Field(default="", validate_default=True)  # required, no default
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 120
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # ── Rate Limiting ────────────────────────────────────────────────────
    RATE_LIMIT_DEFAULT: str = "200/minute"
    RATE_LIMIT_LOGIN: str = "10/minute"
    RATE_LIMIT_CHAT: str = "30/minute"
    RATE_LIMIT_PAYMENT: str = "5/minute"
    TRUSTED_PROXY_HOPS: int = 0  # reverse proxies in front of the app

    # ── AI ───────────────────────────────────────────────────────────────
    AI_PROVIDER: str = "ollama"  # ollama | anthropic | openai
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    ANTHROPIC_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    AI_MODEL: str = "llama3"
    AI_MAX_TOKENS: int = 2048
    AI_TEMPERATURE: float = 0.3

    # ── File Storage ─────────────────────────────────────────────────────
    S3_BUCKET_NAME: Optional[str] = None
    S3_ACCESS_KEY_ID: Optional[str] = None
    S3_SECRET_ACCESS_KEY: Optional[str] = None
    S3_ENDPOINT_URL: Optional[str] = None
    MAX_UPLOAD_SIZE_MB: int = 50

    # ── Email ────────────────────────────────────────────────────────────
    SMTP_HOST: Optional[str] = None
    SMTP_PORT: int = 587
    SMTP_USER: Optional[str] = None
    SMTP_PASSWORD: Optional[str] = None

    # ── Redis ────────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL_ATTENDANCE: int = 300  # 5 min
    CACHE_TTL_DASHBOARD: int = 600  # 10 min

    # ── Deployment ───────────────────────────────────────────────────────
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000"
    ALLOWED_HOSTS: str = "*"

    @field_validator("SECRET_KEY")
    @classmethod
    def require_private_secret_key(cls, value: str) -> str:
        # The old placeholder is public, so tokens signed with it can be forged.
        if not value.strip() or value == "change-this-in-production-immediately":
            raise ValueError("Set SECRET_KEY to a private random value (environment variable or .env file)")
        return value

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"  # .env also holds values the seed script reads


@lru_cache()
def get_settings() -> Settings:
    return Settings()

