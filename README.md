# DrugTrace

DrugTrace is an auditable, recoverable drug-intelligence workflow MVP. It turns a disease or
target query into a source-linked report while preserving task state, tool-call provenance, and
human review history.

> Research intelligence only. This project does not provide clinical diagnosis or treatment advice.

## Day 1 vertical slice

- FastAPI control plane with run creation, status, report, evidence, approval, and cancellation routes.
- Restricted fake Tool Gateway with internal token authentication and eight stable tool IDs.
- PostgreSQL + pgvector schema managed by Alembic.
- Durable state machine and task leases using `FOR UPDATE SKIP LOCKED` on PostgreSQL.
- A worker that checkpoints every stage and reclaims expired leases after a crash.
- Streamlit status UI, Docker Compose, lint/type/test tooling, and GitHub Actions CI.

## Quick start

```bash
cp .env.example .env
docker compose up --build
```

Open the UI at <http://localhost:8501>, API docs at <http://localhost:8000/docs>, and the gateway
health endpoint at <http://localhost:8001/health>.

Create a run directly:

```bash
curl -X POST http://localhost:8000/v1/runs \
  -H "Content-Type: application/json" \
  -d '{"query":"KRAS G12C","query_type":"auto","research_focus":["drugs","literature"],"cache_mode":"live_preferred"}'
```

## Local development

```bash
uv sync --all-groups
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
```

The tests use SQLite for speed, while production and Compose use PostgreSQL. PostgreSQL-specific
lease acquisition is exercised by the repository implementation and Compose smoke test.

## Crash recovery demonstration

1. Start Compose and create a run.
2. Stop the worker while the run is in progress: `docker compose stop worker`.
3. Wait for the 60-second lease to expire, then run `docker compose start worker`.
4. The new worker reclaims the task and continues from the last committed run state.

For a deterministic demo, set `DRUGTRACE_STAGE_DELAY_SECONDS=10`,
`DRUGTRACE_LEASE_SECONDS=5`, and `DRUGTRACE_HEARTBEAT_SECONDS=1`; stop the worker after it acquires a
task, wait five seconds, reset the delay to zero, and recreate the worker.

The integration suite also verifies expired-lease reclamation deterministically.

## Repository status

Day 1 implements an empty-report workflow through a fake gateway. Real ToolUniverse adapters,
evidence normalization, Hermes profiles, RAG, reviewer/validator logic, and approval UI arrive in
Days 2–7 as described in [PLAN.md](PLAN.md).
