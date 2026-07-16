from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from drugtrace.api import create_app
from drugtrace.config import Settings
from drugtrace.db import Database


@dataclass
class ApiHarness:
    client: AsyncClient
    database: Database


@pytest.fixture
async def database(tmp_path: Path) -> AsyncIterator[Database]:
    database = Database(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    await database.create_schema()
    yield database
    await database.dispose()


@pytest.fixture
async def api(tmp_path: Path) -> AsyncIterator[ApiHarness]:
    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'api.db'}", auto_create_schema=True
    )
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield ApiHarness(client=client, database=app.state.database)
