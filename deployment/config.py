"""Environment configuration validator for dev, testing, staging, and production."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AppSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_env: Literal["development", "testing", "staging", "production"] = "development"
    nvidia_api_key: str = ""
    nvidia_model: str = ""
    business_api_url: str = "http://127.0.0.1:8000"
    database_url: str = "sqlite:///local_dev.sqlite"
    a2a_billing_url: str = "http://127.0.0.1:8101/"
    a2a_refund_url: str = "http://127.0.0.1:8102/"
    log_level: str = "INFO"
    cors_origins: str = "http://127.0.0.1:3000"
    request_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    max_concurrency: int = Field(default=10, ge=1, le=200)


def load_and_validate_settings() -> AppSettings:
    env = os.getenv("APP_ENV", "development").lower()
    settings = AppSettings(
        app_env=env,  # type: ignore[arg-type]
        nvidia_api_key=os.getenv("NVIDIA_API_KEY", ""),
        nvidia_model=os.getenv("NVIDIA_MODEL", ""),
        business_api_url=os.getenv("BUSINESS_API_URL", "http://127.0.0.1:8000"),
        database_url=os.getenv("DATABASE_URL", "sqlite:///local_dev.sqlite"),
        a2a_billing_url=os.getenv("A2A_BILLING_URL", "http://127.0.0.1:8101/"),
        a2a_refund_url=os.getenv("A2A_REFUND_URL", "http://127.0.0.1:8102/"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        cors_origins=os.getenv("CORS_ORIGINS", "http://127.0.0.1:3000"),
        request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "30")),
        max_concurrency=int(os.getenv("MAX_CONCURRENCY", "10")),
    )
    if settings.app_env in ("staging", "production"):
        missing = []
        if not settings.nvidia_api_key:
            missing.append("NVIDIA_API_KEY")
        if not settings.nvidia_model:
            missing.append("NVIDIA_MODEL")
        if settings.database_url.startswith("sqlite"):
            missing.append("DATABASE_URL (non-SQLite required for staging/production)")
        if missing:
            raise ValueError(f"Missing required {settings.app_env} environment settings: {missing}")
    return settings
