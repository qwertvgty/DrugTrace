from __future__ import annotations

from functools import lru_cache
from pathlib import Path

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
    gateway_replay_dir: Path = Path(__file__).with_name("replay")
    gateway_total_timeout_seconds: float = Field(default=60, ge=1, le=300)
    gateway_max_retries: int = Field(default=3, ge=0, le=5)
    tooluniverse_workspace: Path = Path(".drugtrace-tooluniverse")
    hermes_use_wsl: bool = False
    hermes_wsl_distro: str | None = None
    hermes_docker_container: str | None = None
    hermes_docker_home: str = "/home/oa/.hermes"
    hermes_cli: str = "hermes"
    hermes_toolsets: str = "memory"
    hermes_planner_profile: str = "drugtrace-planner"
    hermes_reviewer_profile: str = "drugtrace-reviewer"
    hermes_planner_model: str | None = None
    hermes_reviewer_model: str | None = None
    hermes_timeout_seconds: float = Field(default=180, ge=10, le=600)
    max_parallel_tools: int = Field(default=4, ge=1, le=10)
    max_parallel_per_source: int = Field(default=2, ge=1, le=5)
    max_tool_calls_per_run: int = Field(default=20, ge=1, le=100)
    max_planner_repairs: int = Field(default=1, ge=0, le=1)
    max_supplemental_searches: int = Field(default=1, ge=0, le=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
