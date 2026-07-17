from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select

from drugtrace.config import Settings
from drugtrace.db import Database
from drugtrace.models import (
    Claim,
    ClaimEvidence,
    Document,
    DocumentChunk,
    EvidenceItem,
    RawArtifact,
    Task,
    TaskStatus,
    ToolCall,
)
from drugtrace.rag import HashingEmbedder, RagPipeline, chunk_text, reciprocal_rank_fusion
from drugtrace.reporting import ReportComposer, confidence_level, confidence_score
from drugtrace.repository import WorkflowRepository
from drugtrace.schemas import RunCreate
from tests.conftest import ApiHarness


def test_chunking_overlap_and_rrf_are_deterministic() -> None:
    chunks = chunk_text(" ".join(f"token-{index}" for index in range(25)), size=10, overlap=2)
    assert [len(chunk.split()) for chunk in chunks] == [10, 10, 9]
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]
    assert reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60, limit=3)[0][0] == "b"


async def _seed_evidence(database: Database) -> str:
    async with database.sessions() as session:
        repository = WorkflowRepository(session)
        run = await repository.create_run(RunCreate(query="KRAS", query_type="target"))
        run.resolved_entity_json = {
            "name": "KRAS",
            "type": "target",
            "canonical_id": "ENSG00000133703",
        }
        call = ToolCall(
            id="day4-call",
            run_id=run.id,
            tool_id="search_pubmed",
            status="SUCCEEDED",
            normalized_arguments={"query": "KRAS"},
        )
        session.add(call)
        await session.flush()
        artifact = RawArtifact(
            id="day4-raw",
            tool_call_id=call.id,
            sha256="a" * 64,
            payload={"fixture": True},
        )
        session.add(artifact)
        await session.flush()
        now = datetime.now(UTC)
        common = {
            "run_id": run.id,
            "retrieved_at": now,
            "raw_artifact_id": artifact.id,
            "raw_sha256": artifact.sha256,
            "tool_call_id": call.id,
        }
        long_abstract = " ".join(
            [
                "KRAS signaling and targeted inhibition are discussed in this biomedical abstract."
                for _ in range(15)
            ]
        )
        session.add_all(
            [
                EvidenceItem(
                    id="evidence-pubmed",
                    source="pubmed",
                    source_record_id="12345678",
                    source_url="https://pubmed.ncbi.nlm.nih.gov/12345678/",
                    evidence_type="literature",
                    subject="KRAS",
                    predicate="supported_by_literature",
                    object="12345678",
                    title="KRAS targeted inhibition",
                    summary=long_abstract,
                    published_at=now,
                    **common,
                ),
                EvidenceItem(
                    id="evidence-europe",
                    source="europe_pmc",
                    source_record_id="PMC999",
                    source_url="https://europepmc.org/article/PMC/PMC999",
                    evidence_type="literature",
                    subject="KRAS",
                    predicate="supported_by_literature",
                    object="PMC999",
                    title="Independent KRAS review",
                    summary="Independent literature discussing KRAS biology and drug discovery.",
                    published_at=now,
                    **common,
                ),
                EvidenceItem(
                    id="evidence-association",
                    source="open_targets",
                    source_record_id="ENSG00000133703:EFO_0001071",
                    source_url=(
                        "https://platform.opentargets.org/evidence/ENSG00000133703/EFO_0001071"
                    ),
                    evidence_type="target_disease_association",
                    subject="ENSG00000133703",
                    predicate="associated_with",
                    object="lung carcinoma",
                    title="KRAS – lung carcinoma",
                    summary="Open Targets association score: 0.91.",
                    source_updated_at=now,
                    **common,
                ),
                EvidenceItem(
                    id="evidence-trial",
                    source="clinicaltrials_gov",
                    source_record_id="NCT00000001",
                    source_url="https://clinicaltrials.gov/study/NCT00000001",
                    evidence_type="clinical_trial",
                    subject="KRAS",
                    predicate="has_clinical_trial",
                    object="NCT00000001",
                    title="KRAS inhibitor trial",
                    summary="Status: RECRUITING. Conditions: lung cancer.",
                    source_updated_at=now,
                    **common,
                ),
            ]
        )
        session.add(
            Task(
                run_id=run.id,
                task_type="tool",
                planner_task_id="chembl-gap",
                tool_id="search_chembl",
                status=TaskStatus.FAILED,
                error="simulated source outage",
                canonical_args_hash="gap-hash",
                idempotency_key=f"{run.id}:gap",
            )
        )
        await session.commit()
        return run.id


async def test_rag_and_report_keep_claim_evidence_links(database: Database) -> None:
    run_id = await _seed_evidence(database)
    settings = Settings(
        database_url="sqlite+aiosqlite://",
        embedding_backend="hashing",
        rag_chunk_tokens=50,
        rag_chunk_overlap_tokens=10,
    )
    rag = RagPipeline(database, settings, HashingEmbedder())
    assert await rag.normalize(run_id) == 2
    chunk_count = await rag.index(run_id)
    assert chunk_count >= 4
    retrieved = await rag.retrieve(run_id, "KRAS targeted inhibition")
    assert retrieved
    assert {item.evidence_id for item in retrieved}.intersection(
        {"evidence-pubmed", "evidence-europe"}
    )

    composer = ReportComposer(database, rag)
    report = await composer.compose(run_id)
    assert len(report.report_json["claims"]) == 4
    assert report.report_json["source_gaps"][0]["tool_id"] == "search_chembl"
    assert "Evidence evidence" in report.markdown
    assert "data-evidence-id=" in report.html
    assert "https://pubmed.ncbi.nlm.nih.gov/12345678/" in report.html

    repeated = await composer.compose(run_id)
    assert repeated.id == report.id
    async with database.sessions() as session:
        assert await session.scalar(select(func.count()).select_from(Document)) == 2
        assert await session.scalar(select(func.count()).select_from(DocumentChunk)) == chunk_count
        claims = list((await session.scalars(select(Claim))).all())
        links = list((await session.scalars(select(ClaimEvidence))).all())
        assert len(claims) == len(links) == 4
        assert all(claim.confidence_level in {"MEDIUM", "HIGH"} for claim in claims)


async def test_confidence_score_is_bounded(database: Database) -> None:
    run_id = await _seed_evidence(database)
    async with database.sessions() as session:
        item = await session.get(EvidenceItem, "evidence-association")
        assert item is not None
        score = confidence_score(item, independent_sources=2, now=datetime.now(UTC))
    assert 0 <= score <= 1
    assert confidence_level(score) in {"MEDIUM", "HIGH"}
    assert run_id


async def test_evidence_detail_endpoint_returns_only_run_owned_item(api: ApiHarness) -> None:
    run_id = await _seed_evidence(api.database)
    response = await api.client.get(f"/v1/runs/{run_id}/evidence/evidence-pubmed")
    assert response.status_code == 200
    assert response.json()["source_record_id"] == "12345678"

    other = await api.client.post("/v1/runs", json={"query": "EGFR"})
    other_run_id = other.json()["run_id"]
    not_owned = await api.client.get(f"/v1/runs/{other_run_id}/evidence/evidence-pubmed")
    assert not_owned.status_code == 404
