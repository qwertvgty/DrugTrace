from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select

from drugtrace.db import Database
from drugtrace.gateway_tools import TOOL_REGISTRY
from drugtrace.models import Claim, ClaimEvidence, EvidenceItem, Report, ToolCall
from drugtrace.reviewer import ReviewerOutput

IDENTIFIER_PATTERN = re.compile(
    r"\b(?:NCT\d{8}|PMC\d+|PMID\s*:?\s*\d+|CHEMBL\d+|ENSG\d+)\b",
    re.IGNORECASE,
)
URL_PATTERN = re.compile(r"https?://[^\s)\]>]+")


class ReportClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_id: str
    text: str = Field(min_length=1)
    category: str
    evidence_ids: list[str] = Field(min_length=1)
    confidence_score: float = Field(ge=0, le=1)
    confidence_level: Literal["HIGH", "MEDIUM", "LOW"]
    status: str
    as_of: datetime
    conflict_ids: list[str] = Field(default_factory=list)


class StructuredReport(BaseModel):
    model_config = ConfigDict(extra="allow")
    schema_version: str
    run_id: str
    query: str
    generated_at: datetime
    claims: list[ReportClaim]
    evidence: list[dict[str, Any]]
    source_gaps: list[dict[str, Any]] = Field(default_factory=list)


@dataclass(frozen=True)
class ValidationIssue:
    severity: Literal["ERROR", "REVIEW"]
    code: str
    message: str
    claim_id: str | None = None


@dataclass(frozen=True)
class ValidationResult:
    decision: Literal["PASS", "REVIEW", "FAIL"]
    issues: list[ValidationIssue]
    validated_at: str

    def model_dump(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "issues": [asdict(issue) for issue in self.issues],
            "validated_at": self.validated_at,
        }


def expected_confidence_level(score: float) -> str:
    if score >= 0.80:
        return "HIGH"
    if score >= 0.55:
        return "MEDIUM"
    return "LOW"


def _normalize_identifier(value: str) -> str:
    return re.sub(r"[\s:]", "", value).upper()


class DeterministicValidator:
    def __init__(self, database: Database) -> None:
        self.database = database

    async def validate(
        self, run_id: str, reviewer_payload: dict[str, Any] | None = None
    ) -> ValidationResult:
        now = datetime.now(UTC)
        issues: list[ValidationIssue] = []
        async with self.database.sessions() as session:
            report = (
                await session.execute(select(Report).where(Report.run_id == run_id))
            ).scalar_one_or_none()
            if report is None:
                return ValidationResult(
                    "FAIL",
                    [ValidationIssue("ERROR", "REPORT_MISSING", "No report was generated.")],
                    now.isoformat(),
                )
            try:
                structured = StructuredReport.model_validate(report.report_json)
            except ValidationError as exc:
                return ValidationResult(
                    "FAIL",
                    [ValidationIssue("ERROR", "REPORT_SCHEMA", str(exc))],
                    now.isoformat(),
                )
            if structured.run_id != run_id:
                issues.append(
                    ValidationIssue("ERROR", "RUN_ID_MISMATCH", "Report belongs to another run.")
                )
            evidence = list(
                (
                    await session.scalars(select(EvidenceItem).where(EvidenceItem.run_id == run_id))
                ).all()
            )
            claims = list(
                (await session.scalars(select(Claim).where(Claim.run_id == run_id))).all()
            )
            links = list(
                (
                    await session.execute(
                        select(ClaimEvidence.claim_id, ClaimEvidence.evidence_id)
                        .join(Claim, Claim.id == ClaimEvidence.claim_id)
                        .where(Claim.run_id == run_id)
                    )
                ).all()
            )
            replayed_calls = list(
                (
                    await session.scalars(
                        select(ToolCall).where(
                            ToolCall.run_id == run_id, ToolCall.replayed.is_(True)
                        )
                    )
                ).all()
            )

        evidence_by_id = {item.id: item for item in evidence}
        db_claims = {claim.id: claim for claim in claims}
        links_by_claim: dict[str, set[str]] = {}
        for claim_id, evidence_id in links:
            links_by_claim.setdefault(claim_id, set()).add(evidence_id)
        report_claim_ids = [claim.claim_id for claim in structured.claims]
        if len(set(report_claim_ids)) != len(report_claim_ids):
            issues.append(ValidationIssue("ERROR", "DUPLICATE_CLAIM_ID", "Claim IDs repeat."))
        normalized_texts: set[str] = set()
        for claim in structured.claims:
            normalized_text = " ".join(claim.text.casefold().split())
            if normalized_text in normalized_texts:
                issues.append(
                    ValidationIssue(
                        "ERROR", "DUPLICATE_CLAIM", "Duplicate factual claim.", claim.claim_id
                    )
                )
            normalized_texts.add(normalized_text)
            if claim.claim_id not in db_claims:
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        "CLAIM_NOT_PERSISTED",
                        "Claim is absent from the database.",
                        claim.claim_id,
                    )
                )
            cited = set(claim.evidence_ids)
            if len(cited) != len(claim.evidence_ids):
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        "DUPLICATE_EVIDENCE",
                        "Claim cites the same EvidenceItem more than once.",
                        claim.claim_id,
                    )
                )
            if not cited:
                issues.append(
                    ValidationIssue(
                        "ERROR", "UNSOURCED_CLAIM", "Factual claim has no evidence.", claim.claim_id
                    )
                )
                continue
            unknown = cited - evidence_by_id.keys()
            if unknown:
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        "UNKNOWN_EVIDENCE",
                        f"Claim cites evidence outside this run: {sorted(unknown)}",
                        claim.claim_id,
                    )
                )
            if links_by_claim.get(claim.claim_id, set()) != cited:
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        "CLAIM_EVIDENCE_MISMATCH",
                        "Report citations do not match persisted ClaimEvidence links.",
                        claim.claim_id,
                    )
                )
            known_evidence = [
                evidence_by_id[item_id] for item_id in cited if item_id in evidence_by_id
            ]
            corpus = " ".join(
                f"{item.source_record_id} {item.source_url} {item.subject} "
                f"{item.object} {item.title}"
                for item in known_evidence
            )
            allowed_identifiers = {
                _normalize_identifier(match.group(0))
                for match in IDENTIFIER_PATTERN.finditer(corpus)
            }
            used_identifiers = {
                _normalize_identifier(match.group(0))
                for match in IDENTIFIER_PATTERN.finditer(claim.text)
            }
            invented = used_identifiers - allowed_identifiers
            if invented:
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        "INVENTED_IDENTIFIER",
                        "Claim contains identifiers absent from cited evidence: "
                        f"{sorted(invented)}",
                        claim.claim_id,
                    )
                )
            allowed_urls = {item.source_url.rstrip("/") for item in known_evidence}
            used_urls = {match.group(0).rstrip("/") for match in URL_PATTERN.finditer(claim.text)}
            if used_urls - allowed_urls:
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        "INVENTED_URL",
                        "Claim contains a URL absent from cited evidence.",
                        claim.claim_id,
                    )
                )
            expected = expected_confidence_level(claim.confidence_score)
            if claim.confidence_level != expected:
                issues.append(
                    ValidationIssue(
                        "ERROR",
                        "CONFIDENCE_MISMATCH",
                        f"Expected confidence level {expected}.",
                        claim.claim_id,
                    )
                )
            if claim.confidence_level == "LOW":
                issues.append(
                    ValidationIssue(
                        "REVIEW", "LOW_CONFIDENCE", "Low-confidence claim.", claim.claim_id
                    )
                )
            if claim.conflict_ids:
                issues.append(
                    ValidationIssue(
                        "REVIEW",
                        "CLAIM_CONFLICT",
                        "Claim has conflicting evidence.",
                        claim.claim_id,
                    )
                )

        for call in replayed_calls:
            spec = TOOL_REGISTRY.get(call.tool_id)
            if call.replay_snapshot_at is None or spec is None:
                issues.append(
                    ValidationIssue(
                        "REVIEW", "REPLAY_UNKNOWN_AGE", f"Replay used for {call.tool_id}."
                    )
                )
            elif call.replay_snapshot_at < now - timedelta(seconds=spec.ttl_seconds):
                issues.append(
                    ValidationIssue(
                        "REVIEW", "STALE_REPLAY", f"Stale Replay used for {call.tool_id}."
                    )
                )

        if structured.source_gaps:
            issues.append(
                ValidationIssue(
                    "REVIEW",
                    "SOURCE_GAP",
                    f"{len(structured.source_gaps)} planned data source call(s) failed.",
                )
            )

        if reviewer_payload:
            try:
                reviewer = ReviewerOutput.model_validate(reviewer_payload)
            except ValidationError as exc:
                issues.append(ValidationIssue("ERROR", "REVIEW_SCHEMA", str(exc)))
            else:
                if reviewer.decision == "FAIL":
                    issues.append(
                        ValidationIssue(
                            "ERROR",
                            "REVIEWER_FAILURE",
                            f"Reviewer rejected the report: {reviewer.summary}",
                        )
                    )
                elif reviewer.decision == "REVIEW":
                    issues.append(
                        ValidationIssue(
                            "REVIEW",
                            "REVIEWER_ESCALATION",
                            f"Reviewer decision was {reviewer.decision}: {reviewer.summary}",
                        )
                    )
                unsupported = {
                    item.claim_id
                    for item in reviewer.claim_reviews
                    if item.decision == "UNSUPPORTED"
                }
                for claim_id in sorted(unsupported):
                    issues.append(
                        ValidationIssue(
                            "ERROR",
                            "REVIEWER_UNSUPPORTED",
                            "Reviewer marked the claim unsupported.",
                            claim_id,
                        )
                    )

        decision: Literal["PASS", "REVIEW", "FAIL"]
        if any(issue.severity == "ERROR" for issue in issues):
            decision = "FAIL"
        elif issues:
            decision = "REVIEW"
        else:
            decision = "PASS"
        return ValidationResult(decision, issues, now.isoformat())
