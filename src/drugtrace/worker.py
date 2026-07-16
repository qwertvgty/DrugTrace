from __future__ import annotations

import asyncio
import logging

from drugtrace.config import Settings, get_settings
from drugtrace.db import Database
from drugtrace.models import RunStatus
from drugtrace.repository import WorkflowRepository
from drugtrace.state_machine import next_fake_status
from drugtrace.tool_gateway import HttpToolGateway, ToolGateway

logger = logging.getLogger(__name__)


class Worker:
    def __init__(
        self,
        database: Database,
        settings: Settings,
        gateway: ToolGateway | None = None,
    ) -> None:
        self.database = database
        self.settings = settings
        self.gateway = gateway or HttpToolGateway(settings.gateway_url, settings.gateway_token)

    async def _maintain_lease(self, task_id: str, stop: asyncio.Event) -> None:
        while True:
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.settings.heartbeat_seconds)
                return
            except TimeoutError:
                async with self.database.sessions() as session:
                    renewed = await WorkflowRepository(session).heartbeat(
                        task_id,
                        self.settings.worker_id,
                        self.settings.lease_seconds,
                    )
                if not renewed:
                    logger.warning("lost lease for task=%s", task_id)
                    return

    async def run_once(self) -> bool:
        async with self.database.sessions() as session:
            repository = WorkflowRepository(session)
            task = await repository.claim_task(self.settings.worker_id, self.settings.lease_seconds)
            if task is None:
                return False
            run = await repository.get_run(task.run_id)
            if run is None:
                raise RuntimeError(f"task {task.id} references missing run {task.run_id}")
            stop_heartbeat = asyncio.Event()
            heartbeat = asyncio.create_task(self._maintain_lease(task.id, stop_heartbeat))
            try:
                if self.settings.stage_delay_seconds:
                    await asyncio.sleep(self.settings.stage_delay_seconds)
                if RunStatus(run.status) == RunStatus.RETRIEVING:
                    arguments: dict[str, object] = {"query": run.query}
                    response = await self.gateway.invoke(
                        run.id, "resolve_biomedical_entity", arguments
                    )
                    await repository.record_tool_call(
                        run.id, "resolve_biomedical_entity", arguments, response
                    )
                target = next_fake_status(RunStatus(run.status))
                logger.info("checkpointing run=%s %s -> %s", run.id, run.status, target)
                await repository.checkpoint(task.id, self.settings.worker_id, target)
                return True
            finally:
                stop_heartbeat.set()
                await heartbeat

    async def run_forever(self) -> None:
        while True:
            worked = await self.run_once()
            await asyncio.sleep(0 if worked else self.settings.poll_seconds)


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    database = Database(settings.database_url)
    try:
        await Worker(database, settings).run_forever()
    finally:
        await database.dispose()


if __name__ == "__main__":
    asyncio.run(main())
