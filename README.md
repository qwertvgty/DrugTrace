# DrugTrace

DrugTrace is an auditable, recoverable drug-intelligence workflow MVP. It turns a disease or
target query into a source-linked report while preserving task state, tool-call provenance, and
human review history.

> Research intelligence only. This project does not provide clinical diagnosis or treatment advice.

## Days 1–6 vertical slice

- FastAPI control plane with run creation, status, report, evidence, approval, and cancellation routes.
- Restricted Tool Gateway with internal token authentication and eight stable public tool IDs.
- `tooluniverse==1.3.1` is lockfile-pinned; only eight mapped ToolUniverse functions remain loaded.
- Strict Pydantic arguments reject unknown fields, arbitrary URLs, and arbitrary tool execution.
- Open Targets, ClinicalTrials.gov, PubMed, Europe PMC, and ChEMBL response normalizers.
- Append-only raw snapshots, SHA-256 response hashes, normalized `EvidenceItem` rows, and tool-call
  provenance (version, timings, status, retry count, Replay metadata).
- Per-source TTL caching, bounded retry for timeout/429/500/502/503/504, and exact-argument Replay
  fallback.
- PostgreSQL + pgvector schema managed by Alembic.
- Durable state machine and task leases using `FOR UPDATE SKIP LOCKED` on PostgreSQL.
- A worker that checkpoints every stage and reclaims expired leases after a crash.
- Hermes Planner one-shot runner with isolated Planner and Reviewer profiles.
- Schema-validated `ResearchPlan` DAG with one bounded repair attempt.
- Dependency-aware retrieval with global concurrency 4 and per-source concurrency 2.
- Per-run 20-call budget and a single reserved supplemental-search loop.
- Persisted planner stdout, stderr, exit status, latency, model/profile, and token usage.
- Literature normalization into documents, 800-token chunks with 120-token overlap, and 384-dimension
  embeddings using `all-MiniLM-L6-v2` with a deterministic offline fallback.
- pgvector HNSW retrieval plus PostgreSQL full-text search, fused with Reciprocal Rank Fusion.
- Deterministic Claim–Evidence binding, explainable confidence scores, source-gap/conflict screening,
  and versioned JSON, Markdown, and HTML reports.
- Hermes Reviewer support with strict structured output, one repair attempt, reference/tool
  validation, and one bounded supplemental-retrieval round.
- A deterministic publication gate that blocks malformed or unsourced claims, foreign evidence,
  invented PMID/NCT/URLs, duplicate claims/evidence, confidence mismatches, and Reviewer failures.
- PASS, REVIEW, and FAIL routing with human ACCEPT, EDIT, REJECT, and REQUEST_MORE_EVIDENCE actions.
- Versioned, append-only Reviewer, Validator, and human-approval audit records, also embedded in
  refreshed report artifacts.
- Eight labeled Golden Queries, injected support/unsourced/conflict/stale cases, deterministic fault
  injection, and a byte-repeatable offline Replay evaluation report.
- OpenTelemetry traces exported to Jaeger and Prometheus metrics for run stages, tools, LLM tokens,
  model, latency, and estimated cost.
- Streamlit status UI, Docker Compose, lint/type/test tooling, and GitHub Actions CI.

## Quick start

```bash
cp .env.example .env
docker compose up --build
```

Open the UI at <http://localhost:8501>, API docs at <http://localhost:8000/docs>, Jaeger at
<http://localhost:16686>, and Prometheus at <http://localhost:9090>. API and Gateway metrics are at
<http://localhost:8000/metrics> and <http://localhost:8001/metrics>.

The control plane and data services run in Compose. The Agent Worker runs in WSL2 so it can
invoke the Linux Hermes installation. From WSL, after Compose is healthy:

```bash
cd /mnt/d/mzs/DrugTrace
bash scripts/setup_hermes_wsl.sh
uv sync --all-groups --extra rag
DRUGTRACE_DATABASE_URL=postgresql+asyncpg://drugtrace:drugtrace@localhost:5432/drugtrace \
DRUGTRACE_GATEWAY_URL=http://localhost:8001 \
DRUGTRACE_HERMES_USE_WSL=false \
DRUGTRACE_OTEL_ENABLED=true \
DRUGTRACE_OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 \
uv run python -m drugtrace.worker
```

Configure provider credentials separately for both isolated profiles before starting the Worker:

```bash
hermes -p drugtrace-planner model
hermes -p drugtrace-reviewer model
```

Alternatively, an existing Hermes Docker container can be used from a Windows-hosted Worker. Create
the same two profiles inside the container and copy their `SOUL.md` files with:

```powershell
.\scripts\setup_hermes_docker.ps1 -Container hermes-agent
```

Then set:

```dotenv
DRUGTRACE_DATABASE_URL=postgresql+asyncpg://drugtrace:drugtrace@localhost:5432/drugtrace
DRUGTRACE_GATEWAY_URL=http://localhost:8001
DRUGTRACE_HERMES_DOCKER_CONTAINER=hermes-agent
DRUGTRACE_HERMES_DOCKER_HOME=/home/oa/.hermes
```

The Docker compatibility path selects profiles through `HERMES_HOME`, which also works with Hermes
v0.16.0. Planner and Reviewer calls enable only the `memory` toolset, so they do not install or gain
access to browser or terminal tools.

Create a run directly:

```bash
curl -X POST http://localhost:8000/v1/runs \
  -H "Content-Type: application/json" \
  -d '{"query":"KRAS G12C","query_type":"auto","research_focus":["drugs","literature"],"cache_mode":"live_preferred"}'
```

## Local development

```bash
uv sync --all-groups --extra rag
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
```

The tests use SQLite for speed, while production and Compose use PostgreSQL. PostgreSQL-specific
lease acquisition is exercised by the repository implementation and Compose smoke test.

Replay contract tests cover all eight public tools and run without network access. To perform the
optional read-only live smoke test against the three Day 2 core sources:

```bash
uv run python scripts/live_gateway_smoke.py
```

The smoke test queries KRAS through Open Targets, ClinicalTrials.gov, and PubMed and prints only
record counts and the first normalized source identifier. It is intentionally not part of CI.

## Restricted Gateway behavior

The Gateway exposes only:

- `resolve_biomedical_entity`
- `get_target_disease_associations`
- `get_known_drugs`
- `search_clinical_trials`
- `search_pubmed`
- `fetch_pubmed_articles`
- `search_europe_pmc`
- `search_chembl`

`live_preferred` uses a fresh same-argument cache entry first, then calls the live source, and falls
back to a matching Replay fixture only for retryable upstream failures. `live_only` never replays;
`replay_only` never calls a live source. A non-retryable 4xx fails immediately.

## Planner and parallel retrieval

At `PLANNING`, the Worker first resolves the query through the restricted Gateway, then invokes
Hermes using `hermes --profile drugtrace-planner -z <prompt>`. Planner output must validate as a
`ResearchPlan`; malformed JSON or schema violations get one repair attempt. The prompt exposes only
the eight public Gateway tools and canonical identifiers returned by entity resolution.

At `RETRIEVING`, ready DAG tasks execute concurrently. Completed tasks are never repeated after a
restart, failed sources are recorded without aborting successful independent sources, and tasks with
failed dependencies are marked accordingly. Europe PMC and ChEMBL are included alongside the three
Day 2 core sources.

## RAG and structured reports

At `NORMALIZING`, PubMed and Europe PMC evidence becomes an immutable document linked to its
`EvidenceItem`. At `INDEXING`, documents are split into approximately 800-token chunks with
120-token overlap and embedded into 384 dimensions. The optional `rag` dependency installs
`sentence-transformers/all-MiniLM-L6-v2`; `DRUGTRACE_EMBEDDING_BACKEND=auto` falls back to a
deterministic hashing embedder when that local model is unavailable, keeping Replay/CI runs offline.

At retrieval time, pgvector cosine Top 20 and PostgreSQL full-text Top 20 rankings are merged by RRF
and limited to ten contexts. SQLite tests execute the equivalent ranking in memory. At
`SYNTHESIZING`, the deterministic composer creates factual Claims only from persisted evidence,
stores every Claim–Evidence link, computes an explainable confidence heuristic, and records source
gaps and initial clinical-status conflicts.

The report API returns JSON, Markdown, and standalone HTML. Every claim contains an internal
`EvidenceItem` link and a separate external source link; the Streamlit UI exposes all three formats
as downloads.

## Review, validation, and approval

At `REVIEWING`, the isolated `drugtrace-reviewer` Hermes profile receives only the current report,
current-run evidence, and schemas for the eight restricted tools. Its claim and evidence references
are validated deterministically. If necessary, it may request one budgeted supplemental retrieval
round; the report is then rebuilt and reviewed again with further retrieval disabled.

At `VALIDATING`, a non-LLM quality gate independently checks report schema, persisted
Claim–Evidence links, identifiers, URLs, time/confidence fields, duplicates, conflicts, Replay age,
source gaps, and Reviewer findings. Clean output completes as `PASS`; reviewable risk becomes
`WAITING_APPROVAL`; publication-breaking errors make the run `FAILED`.

The Streamlit approval page shows flagged claims, reasons, supporting/conflicting source links, and
retrieval timestamps. Decisions are sent to `POST /v1/runs/{run_id}/approval`. Human edits preserve
the previous text, rejections disappear from refreshed reports, and every action records operator,
time, note, and run version. Reviewer/Validator and approval history are available from the
`/reviews` and `/approvals` endpoints.

## Replay evaluation and observability

The committed [Golden dataset](evaluation/golden_dataset.json) contains four disease and four target
queries, labeled relevant evidence, and supported, unsourced, conflicting, and stale Claim cases.
Run the evaluation without network or model access:

```bash
uv run python scripts/run_replay_evaluation.py
```

It deterministically regenerates [JSON](evaluation/results/day6-replay.json) and
[Markdown](evaluation/results/day6-replay.md) results, including sample sizes for every metric. CI
reruns the command and fails if the committed artifacts change. The fault suite injects 429, 500,
503, timeout, invalid JSON, full source failure, and expired Worker leases.

With `DRUGTRACE_OTEL_ENABLED=true`, API, Gateway, SQLAlchemy, Worker stages, and propagated Gateway
calls export OTLP traces to Jaeger. Prometheus scrapes API and Gateway inside Compose and the WSL or
Windows Worker on port `9002`. Worker metrics include stage latency and Hermes token/model/latency/
cost completeness; unknown model pricing is explicitly recorded as zero rather than omitted.

## Crash recovery demonstration

1. Start Compose and create a run.
2. Stop the WSL worker process with `Ctrl+C` while the run is in progress.
3. Wait for the 60-second lease to expire, then run the WSL worker command again.
4. The restarted worker reclaims the task and continues from the last committed run state.

For a deterministic demo, set `DRUGTRACE_STAGE_DELAY_SECONDS=10`,
`DRUGTRACE_LEASE_SECONDS=5`, and `DRUGTRACE_HEARTBEAT_SECONDS=1`; stop the WSL process after it
acquires a task, wait five seconds, reset the delay to zero, and restart it.

The integration suite also verifies expired-lease reclamation deterministically.

## Repository status

Day 6 completes Golden Query evaluation, systematic fault injection, OpenTelemetry/Jaeger,
Prometheus metrics, and repeatable offline Replay reporting. Day 7 remains the interview/demo
packaging pass described in [PLAN.md](PLAN.md).
