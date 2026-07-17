from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest
from sqlalchemy import select

from drugtrace.config import Settings
from drugtrace.db import Database
from drugtrace.hermes import HermesInvocation
from drugtrace.models import Claim, Report, Run, RunStatus, Task, TaskStatus
from drugtrace.rag import HashingEmbedder, RagPipeline
from drugtrace.reporting import ReportComposer
from drugtrace.repository import WorkflowRepository
from drugtrace.reviewer import HermesReviewer, ReviewerOutputError
from drugtrace.validator import DeterministicValidator
from tests.conftest import ApiHarness
from tests.test_rag_reporting import _seed_evidence


class SequencedReviewRunner:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.prompts: list[str] = []

    async def run(self, profile: str, prompt: str, model: str | None = None) -> HermesInvocation:
        self.prompts.append(prompt)
        output = self.outputs.pop(0)
        return HermesInvocation(
            profile=profile,
            model=model,
            prompt=prompt,
            stdout=output,
            stderr="",
            exit_code=0,
            duration_ms=1,
            input_tokens=10,
            output_tokens=10,
            total_tokens=20,
            token_usage_estimated=False,
        )


def _review_output(claim_id: str = "claim-1", evidence_id: str = "evidence-1") -> str:
    return json.dumps(
        {
            "decision": "PASS",
            "claim_reviews": [
                {
                    "claim_id": claim_id,
                    "decision": "SUPPORTED",
                    "rationale": "The cited evidence directly supports the claim.",
                    "evidence_ids": [evidence_id],
                }
            ],
            "conflicts": [],
            "additional_search_requests": [],
            "summary": "All claims are supported.",
        }
    )


async def test_reviewer_repairs_invalid_json_and_rejects_foreign_ids() -> None:
    report = {"claims": [{"claim_id": "claim-1"}]}
    evidence = [{"evidence_id": "evidence-1"}]
    runner = SequencedReviewRunner(["not-json", _review_output()])
    generation = await HermesReviewer(runner, "drugtrace-reviewer").review(
        report=report,
        evidence=evidence,
        allow_additional_search=True,
    )
    assert generation.repair_count == 1
    assert "failed deterministic validation" in runner.prompts[1]

    invalid = HermesReviewer(
        SequencedReviewRunner([_review_output(claim_id="foreign-claim")]),
        "drugtrace-reviewer",
        max_repairs=0,
    )
    with pytest.raises(ReviewerOutputError, match="unknown claim_id"):
        await invalid.review(
            report=report,
            evidence=evidence,
            allow_additional_search=False,
        )


async def _compose(database: Database) -> tuple[str, ReportComposer]:
    run_id = await _seed_evidence(database)
    settings = Settings(
        database_url="sqlite+aiosqlite://",
        embedding_backend="hashing",
        rag_chunk_tokens=50,
        rag_chunk_overlap_tokens=10,
    )
    rag = RagPipeline(database, settings, HashingEmbedder())
    await rag.normalize(run_id)
    await rag.index(run_id)
    composer = ReportComposer(database, rag)
    await composer.compose(run_id)
    return run_id, composer


async def test_validator_blocks_unsourced_claim_and_wrong_pmid(database: Database) -> None:
    run_id, _ = await _compose(database)
    async with database.sessions() as session:
        report = (await session.scalars(select(Report).where(Report.run_id == run_id))).one()
        unsourced: dict[str, Any] = {
            "claim_id": "injected-unsourced",
            "text": "An unsupported factual assertion.",
            "category": "literature",
            "evidence_ids": [],
            "confidence_score": 0.9,
            "confidence_level": "HIGH",
            "status": "SUPPORTED",
            "as_of": report.report_json["generated_at"],
            "conflict_ids": [],
        }
        report.report_json = {
            **report.report_json,
            "claims": [*report.report_json["claims"], unsourced],
        }
        await session.commit()
    result = await DeterministicValidator(database).validate(run_id)
    assert result.decision == "FAIL"
    assert result.issues[0].code == "REPORT_SCHEMA"

    async with database.sessions() as session:
        report = (await session.scalars(select(Report).where(Report.run_id == run_id))).one()
        valid_claims = [
            item
            for item in report.report_json["claims"]
            if item["claim_id"] != "injected-unsourced"
        ]
        literature = next(item for item in valid_claims if item["category"] == "literature")
        literature["text"] += " PMID: 99999999"
        report.report_json = {**report.report_json, "claims": valid_claims}
        await session.commit()
    result = await DeterministicValidator(database).validate(run_id)
    assert result.decision == "FAIL"
    assert "INVENTED_IDENTIFIER" in {issue.code for issue in result.issues}


async def test_validator_routes_conflict_and_source_gap_to_review(database: Database) -> None:
    run_id, _ = await _compose(database)
    async with database.sessions() as session:
        report = (await session.scalars(select(Report).where(Report.run_id == run_id))).one()
        updated = deepcopy(report.report_json)
        first = updated["claims"][0]
        first["conflict_ids"] = [updated["claims"][1]["claim_id"]]
        report.report_json = updated
        claim = await session.get(Claim, first["claim_id"])
        assert claim is not None
        claim.conflict_ids = first["conflict_ids"]
        await session.commit()
    result = await DeterministicValidator(database).validate(run_id)
    assert result.decision == "REVIEW"
    codes = {issue.code for issue in result.issues}
    assert {"CLAIM_CONFLICT", "SOURCE_GAP"}.issubset(codes)


async def test_validator_blocks_duplicate_evidence_and_reviewer_failure(
    database: Database,
) -> None:
    run_id, _ = await _compose(database)
    async with database.sessions() as session:
        report = (await session.scalars(select(Report).where(Report.run_id == run_id))).one()
        updated = deepcopy(report.report_json)
        updated["claims"][0]["evidence_ids"] *= 2
        report.report_json = updated
        await session.commit()
    reviewer_payload = {
        "decision": "FAIL",
        "claim_reviews": [],
        "conflicts": [],
        "additional_search_requests": [],
        "summary": "The report is not safe to publish.",
    }
    result = await DeterministicValidator(database).validate(run_id, reviewer_payload)
    assert result.decision == "FAIL"
    assert {"DUPLICATE_EVIDENCE", "REVIEWER_FAILURE"}.issubset(
        {issue.code for issue in result.issues}
    )


async def _set_waiting(database: Database, run_id: str, claim_id: str) -> None:
    async with database.sessions() as session:
        stored_run = await session.get(Run, run_id)
        assert stored_run is not None
        stored_run.status = RunStatus.WAITING_APPROVAL
        claim = await session.get(Claim, claim_id)
        assert claim is not None
        claim.status = "PENDING_REVIEW"
        pipeline = (
            await session.scalars(
                select(Task).where(Task.run_id == run_id, Task.task_type == "pipeline")
            )
        ).one()
        pipeline.status = TaskStatus.COMPLETED
        await session.commit()


async def test_edit_approval_updates_report_and_audit(api: ApiHarness) -> None:
    run_id, _ = await _compose(api.database)
    async with api.database.sessions() as session:
        claim = (await session.scalars(select(Claim).where(Claim.run_id == run_id))).first()
        assert claim is not None
        claim_id = claim.id
    await _set_waiting(api.database, run_id, claim_id)

    response = await api.client.post(
        f"/v1/runs/{run_id}/approval",
        json={
            "action": "EDIT",
            "claim_id": claim_id,
            "edited_text": "Human-edited, evidence-bound KRAS claim.",
            "note": "Clarified wording.",
            "operator": "reviewer@example.test",
        },
    )
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "COMPLETED"
    report = await api.client.get(f"/v1/runs/{run_id}/report")
    assert "Human-edited" in report.json()["markdown"]
    assert report.json()["report_json"]["approvals"][0]["run_version"] == 2
    approvals = await api.client.get(f"/v1/runs/{run_id}/approvals")
    assert approvals.json()["items"][0]["previous_text"]
    assert approvals.json()["items"][0]["operator"] == "reviewer@example.test"


async def test_approval_rejects_unknown_claim(api: ApiHarness) -> None:
    run_id, _ = await _compose(api.database)
    async with api.database.sessions() as session:
        claim = (await session.scalars(select(Claim).where(Claim.run_id == run_id))).first()
        assert claim is not None
    await _set_waiting(api.database, run_id, claim.id)
    response = await api.client.post(
        f"/v1/runs/{run_id}/approval",
        json={"action": "ACCEPT", "claim_id": "missing-claim"},
    )
    assert response.status_code == 409


async def test_more_evidence_approval_resumes_retrieval_once(api: ApiHarness) -> None:
    run_id, _ = await _compose(api.database)
    async with api.database.sessions() as session:
        claim = (await session.scalars(select(Claim).where(Claim.run_id == run_id))).first()
        assert claim is not None
        claim_id = claim.id
    await _set_waiting(api.database, run_id, claim_id)
    response = await api.client.post(
        f"/v1/runs/{run_id}/approval",
        json={
            "action": "REQUEST_MORE_EVIDENCE",
            "claim_id": claim_id,
            "tool_id": "search_pubmed",
            "arguments": {"query": "KRAS resistance", "limit": 5},
            "objective": "Find resistance literature",
        },
    )
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "RETRIEVING"
    assert (await api.client.get(f"/v1/runs/{run_id}/report")).status_code == 404
    async with api.database.sessions() as session:
        supplemental = list(
            (
                await session.scalars(
                    select(Task).where(Task.run_id == run_id, Task.is_supplemental.is_(True))
                )
            ).all()
        )
        assert len(supplemental) == 1
        assert supplemental[0].tool_id == "search_pubmed"
        run = await WorkflowRepository(session).get_run(run_id)
        assert run is not None and run.supplemental_searches_used == 1
