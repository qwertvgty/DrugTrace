from __future__ import annotations

import html
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from drugtrace.db import Database
from drugtrace.models import (
    Approval,
    Claim,
    ClaimEvidence,
    EvidenceItem,
    Report,
    Run,
    Task,
    TaskStatus,
    new_id,
)
from drugtrace.rag import RagPipeline, RetrievedChunk

SOURCE_AUTHORITY = {
    "open_targets": 0.95,
    "clinicaltrials_gov": 0.95,
    "pubmed": 0.90,
    "europe_pmc": 0.90,
    "chembl": 0.90,
}
CATEGORY_BY_TYPE = {
    "target_disease_association": "disease_association",
    "known_drug": "drug",
    "clinical_trial": "clinical_trial",
    "literature": "literature",
    "chemical_compound": "drug",
    "entity_resolution": "entity",
}
SECTION_TITLES = {
    "entity": "Query entity and disambiguation",
    "disease_association": "Target–disease associations",
    "drug": "Known drugs and compounds",
    "clinical_trial": "Clinical trials and competitive landscape",
    "literature": "Literature support",
}
ACTIVE_STATUSES = {"RECRUITING", "ACTIVE_NOT_RECRUITING", "ENROLLING_BY_INVITATION"}
STOPPED_STATUSES = {"TERMINATED", "WITHDRAWN", "SUSPENDED"}
STATUS_PATTERN = re.compile(r"Status:\s*([A-Z_]+)", re.IGNORECASE)


@dataclass(frozen=True)
class ScoredClaim:
    claim_id: str
    text: str
    category: str
    evidence_ids: list[str]
    confidence_score: float
    confidence_level: str
    status: str
    as_of: datetime
    conflict_ids: list[str]


def confidence_score(item: EvidenceItem, independent_sources: int, now: datetime) -> float:
    authority = SOURCE_AUTHORITY.get(item.source, 0.65)
    directness = 0.95 if item.evidence_type != "literature" else 0.70
    corroboration = min(1.0, 0.45 + 0.25 * max(0, independent_sources - 1))
    date = item.source_updated_at or item.published_at
    if date is None:
        freshness = 0.50
    else:
        aware_date = date if date.tzinfo else date.replace(tzinfo=UTC)
        age_days = max(0, (now - aware_date).days)
        freshness = 1.0 if age_days <= 730 else 0.80 if age_days <= 1825 else 0.55
    required = (
        item.source_record_id,
        item.source_url,
        item.subject,
        item.predicate,
        item.object,
        item.title,
        item.summary,
    )
    completeness = sum(bool(value.strip()) for value in required) / len(required)
    return round(
        0.35 * authority
        + 0.25 * directness
        + 0.20 * corroboration
        + 0.10 * freshness
        + 0.10 * completeness,
        3,
    )


def confidence_level(score: float) -> str:
    if score >= 0.80:
        return "HIGH"
    if score >= 0.55:
        return "MEDIUM"
    return "LOW"


def claim_text(item: EvidenceItem) -> str:
    if item.evidence_type == "target_disease_association":
        return f"{item.subject} is associated with {item.object} in Open Targets."
    if item.evidence_type == "known_drug":
        return f"{item.object} is listed as a known drug targeting {item.subject}."
    if item.evidence_type == "clinical_trial":
        return f"Clinical trial {item.source_record_id} is registered for {item.subject}."
    if item.evidence_type == "chemical_compound":
        return f"{item.object} is a ChEMBL compound match for {item.subject}."
    if item.evidence_type == "entity_resolution":
        return f"{item.subject} resolves to {item.object} ({item.source_record_id})."
    return f"{item.title} provides literature evidence related to {item.subject}."


def _conflicting_evidence(evidence: list[EvidenceItem]) -> dict[str, set[str]]:
    by_record: dict[tuple[str, str], list[EvidenceItem]] = defaultdict(list)
    for item in evidence:
        by_record[(item.source, item.source_record_id)].append(item)
    conflicts: dict[str, set[str]] = defaultdict(set)
    for items in by_record.values():
        statuses: dict[str, list[EvidenceItem]] = defaultdict(list)
        for item in items:
            match = STATUS_PATTERN.search(item.summary)
            if match:
                statuses[match.group(1).upper()].append(item)
        has_active = any(status in ACTIVE_STATUSES for status in statuses)
        has_stopped = any(status in STOPPED_STATUSES for status in statuses)
        if not (has_active and has_stopped):
            continue
        for left in items:
            for right in items:
                if left.id != right.id:
                    conflicts[left.id].add(right.id)
    return conflicts


class ReportComposer:
    def __init__(self, database: Database, rag: RagPipeline) -> None:
        self.database = database
        self.rag = rag

    async def compose(self, run_id: str) -> Report:
        async with self.database.sessions() as session:
            existing = (
                await session.execute(select(Report).where(Report.run_id == run_id))
            ).scalar_one_or_none()
            if existing is not None:
                return existing
            run = await session.get(Run, run_id)
            if run is None:
                raise LookupError("run not found")
            evidence = list(
                (
                    await session.scalars(
                        select(EvidenceItem)
                        .where(EvidenceItem.run_id == run_id)
                        .order_by(EvidenceItem.retrieved_at, EvidenceItem.id)
                    )
                ).all()
            )
            source_gaps = list(
                (
                    await session.scalars(
                        select(Task)
                        .where(
                            Task.run_id == run_id,
                            Task.task_type == "tool",
                            Task.status == TaskStatus.FAILED,
                        )
                        .order_by(Task.planner_task_id)
                    )
                ).all()
            )
            approvals = list(
                (
                    await session.scalars(
                        select(Approval)
                        .where(Approval.run_id == run_id)
                        .order_by(Approval.created_at)
                    )
                ).all()
            )

        retrieved = await self.rag.retrieve(run_id, run.query) if evidence else []
        now = datetime.now(UTC)
        claims = self._claims(evidence, now)
        report_json = self._report_json(
            run, evidence, claims, retrieved, source_gaps, approvals, now
        )
        markdown = self._markdown(run, evidence, claims, source_gaps, approvals, now)
        rendered_html = self._html(run, evidence, claims, source_gaps, approvals, now)

        async with self.database.sessions() as session:
            # A retry after a concurrent composer completed should return its artifact.
            existing = (
                await session.execute(select(Report).where(Report.run_id == run_id))
            ).scalar_one_or_none()
            if existing is not None:
                return existing
            for item in claims:
                if not item.evidence_ids:
                    raise ValueError("a factual claim cannot be persisted without evidence")
                session.add(
                    Claim(
                        id=item.claim_id,
                        run_id=run_id,
                        text=item.text,
                        category=item.category,
                        confidence_score=item.confidence_score,
                        confidence_level=item.confidence_level,
                        status=item.status,
                        as_of=item.as_of,
                        conflict_ids=item.conflict_ids,
                    )
                )
                for evidence_id in item.evidence_ids:
                    session.add(ClaimEvidence(claim_id=item.claim_id, evidence_id=evidence_id))
            report = Report(
                id=new_id(),
                run_id=run_id,
                report_json=report_json,
                markdown=markdown,
                html=rendered_html,
            )
            session.add(report)
            await session.commit()
            await session.refresh(report)
            return report

    async def refresh(self, run_id: str) -> Report:
        async with self.database.sessions() as session:
            run = await session.get(Run, run_id)
            report = (
                await session.execute(select(Report).where(Report.run_id == run_id))
            ).scalar_one_or_none()
            if run is None or report is None:
                raise LookupError("run or report not found")
            evidence = list(
                (
                    await session.scalars(
                        select(EvidenceItem)
                        .where(EvidenceItem.run_id == run_id)
                        .order_by(EvidenceItem.retrieved_at, EvidenceItem.id)
                    )
                ).all()
            )
            stored_claims = list(
                (
                    await session.scalars(
                        select(Claim).where(
                            Claim.run_id == run_id,
                            Claim.status != "REJECTED",
                        )
                    )
                ).all()
            )
            link_rows = list(
                (
                    await session.execute(
                        select(ClaimEvidence.claim_id, ClaimEvidence.evidence_id)
                        .join(Claim, Claim.id == ClaimEvidence.claim_id)
                        .where(Claim.run_id == run_id)
                    )
                ).all()
            )
            source_gaps = list(
                (
                    await session.scalars(
                        select(Task).where(
                            Task.run_id == run_id,
                            Task.task_type == "tool",
                            Task.status == TaskStatus.FAILED,
                        )
                    )
                ).all()
            )
            approvals = list(
                (
                    await session.scalars(
                        select(Approval)
                        .where(Approval.run_id == run_id)
                        .order_by(Approval.created_at)
                    )
                ).all()
            )
            links: dict[str, list[str]] = defaultdict(list)
            for claim_id, evidence_id in link_rows:
                links[claim_id].append(evidence_id)
            claims = [
                ScoredClaim(
                    claim_id=claim.id,
                    text=claim.text,
                    category=claim.category,
                    evidence_ids=links[claim.id],
                    confidence_score=claim.confidence_score,
                    confidence_level=claim.confidence_level,
                    status=claim.status,
                    as_of=claim.as_of,
                    conflict_ids=claim.conflict_ids,
                )
                for claim in stored_claims
            ]
            retrieved = await self.rag.retrieve(run_id, run.query) if evidence else []
            now = datetime.now(UTC)
            report.report_json = self._report_json(
                run, evidence, claims, retrieved, source_gaps, approvals, now
            )
            report.markdown = self._markdown(run, evidence, claims, source_gaps, approvals, now)
            report.html = self._html(run, evidence, claims, source_gaps, approvals, now)
            await session.commit()
            await session.refresh(report)
            return report

    @staticmethod
    def _claims(evidence: list[EvidenceItem], now: datetime) -> list[ScoredClaim]:
        sources_by_category: dict[str, set[str]] = defaultdict(set)
        for item in evidence:
            sources_by_category[CATEGORY_BY_TYPE.get(item.evidence_type, "other")].add(item.source)
        conflicts = _conflicting_evidence(evidence)
        claim_ids = {item.id: new_id() for item in evidence}
        claims: list[ScoredClaim] = []
        for item in evidence:
            category = CATEGORY_BY_TYPE.get(item.evidence_type, "other")
            score = confidence_score(item, len(sources_by_category[category]), now)
            conflict_ids = [claim_ids[evidence_id] for evidence_id in sorted(conflicts[item.id])]
            claims.append(
                ScoredClaim(
                    claim_id=claim_ids[item.id],
                    text=claim_text(item),
                    category=category,
                    evidence_ids=[item.id],
                    confidence_score=score,
                    confidence_level=confidence_level(score),
                    status="CONFLICT" if conflict_ids else "SUPPORTED",
                    as_of=now,
                    conflict_ids=conflict_ids,
                )
            )
        return claims

    @staticmethod
    def _report_json(
        run: Run,
        evidence: list[EvidenceItem],
        claims: list[ScoredClaim],
        retrieved: list[RetrievedChunk],
        source_gaps: list[Task],
        approvals: list[Approval],
        now: datetime,
    ) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "run_id": run.id,
            "query": run.query,
            "resolved_entity": run.resolved_entity_json,
            "generated_at": now.isoformat(),
            "claims": [
                {
                    "claim_id": claim.claim_id,
                    "text": claim.text,
                    "category": claim.category,
                    "evidence_ids": claim.evidence_ids,
                    "confidence_score": claim.confidence_score,
                    "confidence_level": claim.confidence_level,
                    "status": claim.status,
                    "as_of": claim.as_of.isoformat(),
                    "conflict_ids": claim.conflict_ids,
                }
                for claim in claims
            ],
            "evidence": [
                {
                    "evidence_id": item.id,
                    "source": item.source,
                    "source_record_id": item.source_record_id,
                    "source_url": item.source_url,
                    "title": item.title,
                    "retrieved_at": item.retrieved_at.isoformat(),
                }
                for item in evidence
            ],
            "retrieval_context": [
                {
                    "chunk_id": chunk.chunk_id,
                    "evidence_id": chunk.evidence_id,
                    "rrf_score": chunk.score,
                    "vector_rank": chunk.vector_rank,
                    "keyword_rank": chunk.keyword_rank,
                    "content": chunk.content[:1000],
                }
                for chunk in retrieved
            ],
            "conflicts": [claim.claim_id for claim in claims if claim.conflict_ids],
            "source_gaps": [
                {"task_id": task.planner_task_id, "tool_id": task.tool_id, "error": task.error}
                for task in source_gaps
            ],
            "approvals": [
                {
                    "approval_id": approval.id,
                    "created_at": approval.created_at.isoformat(),
                    **approval.payload,
                }
                for approval in approvals
            ],
            "methodology": {
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2 or hashing fallback",
                "vector_candidates": 20,
                "keyword_candidates": 20,
                "fusion": "reciprocal_rank_fusion",
                "final_context": 10,
                "confidence_is_statistical_probability": False,
            },
            "notice": "Research intelligence only; not for clinical decision-making.",
        }

    @staticmethod
    def _markdown(
        run: Run,
        evidence: list[EvidenceItem],
        claims: list[ScoredClaim],
        source_gaps: list[Task],
        approvals: list[Approval],
        now: datetime,
    ) -> str:
        evidence_by_id = {item.id: item for item in evidence}
        lines = [
            f"# DrugTrace report: {run.query}",
            "",
            f"Generated: {now.isoformat()}",
            "",
            "> Research intelligence only; not for clinical decision-making.",
        ]
        grouped: dict[str, list[ScoredClaim]] = defaultdict(list)
        for claim in claims:
            grouped[claim.category].append(claim)
        for category in ("entity", "disease_association", "drug", "clinical_trial", "literature"):
            lines.extend(["", f"## {SECTION_TITLES[category]}", ""])
            category_claims = grouped.get(category, [])
            if not category_claims:
                lines.append("No evidence retrieved.")
                continue
            for claim in category_claims:
                references = []
                for evidence_id in claim.evidence_ids:
                    item = evidence_by_id[evidence_id]
                    references.append(
                        f"[Evidence {evidence_id[:8]}]"
                        f"(/v1/runs/{run.id}/evidence/{evidence_id}) "
                        f"[{item.source}:{item.source_record_id}]({item.source_url})"
                    )
                lines.append(
                    f"- {claim.text} ({claim.confidence_level} {claim.confidence_score:.3f}) "
                    + " ".join(references)
                )
        lines.extend(["", "## Conflicts and evidence gaps", ""])
        conflicts = [claim for claim in claims if claim.conflict_ids]
        if conflicts:
            lines.extend(f"- Conflict flagged for claim `{claim.claim_id}`." for claim in conflicts)
        if source_gaps:
            lines.extend(
                f"- Source gap: `{task.tool_id}` failed — {task.error or 'unknown error'}."
                for task in source_gaps
            )
        if not conflicts and not source_gaps:
            lines.append("No deterministic conflicts or source gaps detected.")
        lines.extend(["", "## Human approvals", ""])
        if approvals:
            lines.extend(
                "- "
                f"{approval.payload.get('action', 'UNKNOWN')} by "
                f"{approval.payload.get('operator', 'unknown')} at "
                f"{approval.created_at.isoformat()} "
                f"(run version {approval.payload.get('run_version', 'unknown')})."
                for approval in approvals
            )
        else:
            lines.append("No human approval recorded.")
        lines.extend(
            [
                "",
                "## Method",
                "",
                "Literature context uses 384-dimensional embeddings, PostgreSQL full-text search, "
                "and Reciprocal Rank Fusion. Every factual claim above is bound to an "
                "EvidenceItem.",
                "",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _html(
        run: Run,
        evidence: list[EvidenceItem],
        claims: list[ScoredClaim],
        source_gaps: list[Task],
        approvals: list[Approval],
        now: datetime,
    ) -> str:
        evidence_by_id = {item.id: item for item in evidence}
        sections: list[str] = []
        for category, title in SECTION_TITLES.items():
            entries = []
            for claim in (item for item in claims if item.category == category):
                links = " ".join(
                    (
                        f'<a href="/v1/runs/{html.escape(run.id)}/evidence/'
                        f'{html.escape(evidence_id)}" '
                        f'data-evidence-id="{html.escape(evidence_id)}">'
                        f"Evidence {html.escape(evidence_id[:8])}</a> "
                        f'<a href="{html.escape(evidence_by_id[evidence_id].source_url)}">'
                        f"{html.escape(evidence_by_id[evidence_id].source)}:"
                        f"{html.escape(evidence_by_id[evidence_id].source_record_id)}</a>"
                    )
                    for evidence_id in claim.evidence_ids
                )
                entries.append(
                    f"<li>{html.escape(claim.text)} "
                    f"<strong>{claim.confidence_level} {claim.confidence_score:.3f}</strong> "
                    f"{links}</li>"
                )
            body = (
                "<ul>" + "".join(entries) + "</ul>" if entries else "<p>No evidence retrieved.</p>"
            )
            sections.append(f"<section><h2>{html.escape(title)}</h2>{body}</section>")
        gaps = "".join(
            f"<li>{html.escape(task.tool_id or 'unknown')}: "
            f"{html.escape(task.error or 'error')}</li>"
            for task in source_gaps
        )
        approval_items = "".join(
            "<li>"
            f"{html.escape(str(approval.payload.get('action', 'UNKNOWN')))} by "
            f"{html.escape(str(approval.payload.get('operator', 'unknown')))} at "
            f"{html.escape(approval.created_at.isoformat())} "
            "(run version "
            f"{html.escape(str(approval.payload.get('run_version', 'unknown')))})"
            "</li>"
            for approval in approvals
        )
        return (
            '<!doctype html><html><head><meta charset="utf-8">'
            f"<title>DrugTrace report: {html.escape(run.query)}</title></head><body>"
            f"<h1>DrugTrace report: {html.escape(run.query)}</h1>"
            f"<p>Generated: {html.escape(now.isoformat())}</p>"
            "<p><strong>Research intelligence only; not for clinical decision-making.</strong></p>"
            + "".join(sections)
            + "<section><h2>Source gaps</h2>"
            + (f"<ul>{gaps}</ul>" if gaps else "<p>None detected.</p>")
            + "</section><section><h2>Human approvals</h2>"
            + (f"<ul>{approval_items}</ul>" if approval_items else "<p>None recorded.</p>")
            + "</section></body></html>"
        )
