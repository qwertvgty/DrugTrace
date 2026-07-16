from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DRUGTRACE_", env_file=".env", extra="ignore")

    database_url: str = "sqlite+aiosqlite:///./drugtrace.db"
    gateway_url: str = "http://localhost:8001"
    gateway_token: str = "change-me"
    worker_id: str = "worker-1"
    lease_seconds: int = Field(default=60, ge=5)
    heartbeat_seconds: int = Field(default=15, ge=1)
    poll_seconds: float = Field(default=1.0, ge=0.05)
    stage_delay_seconds: float = Field(default=0.0, ge=0)
    auto_create_schema: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
