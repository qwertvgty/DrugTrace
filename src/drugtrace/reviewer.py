from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from drugtrace.gateway_tools import TOOL_REGISTRY
from drugtrace.hermes import AgentRunner, HermesInvocation
from drugtrace.planner import extract_json


class ClaimReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_id: str
    decision: Literal["SUPPORTED", "UNSUPPORTED", "CONFLICT"]
    rationale: str = Field(min_length=1, max_length=1000)
    evidence_ids: list[str] = Field(default_factory=list)


class ReviewConflict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_ids: list[str] = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    description: str = Field(min_length=1, max_length=1000)


class AdditionalSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objective: str = Field(min_length=1, max_length=500)
    tool_id: str
    arguments: dict[str, Any]


class ReviewerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["PASS", "REVIEW", "FAIL"]
    claim_reviews: list[ClaimReview] = Field(default_factory=list)
    conflicts: list[ReviewConflict] = Field(default_factory=list)
    additional_search_requests: list[AdditionalSearchRequest] = Field(default_factory=list)
    summary: str = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def decision_matches_findings(self) -> ReviewerOutput:
        has_problem = self.conflicts or any(
            item.decision in {"UNSUPPORTED", "CONFLICT"} for item in self.claim_reviews
        )
        if self.decision == "PASS" and has_problem:
            raise ValueError("PASS cannot contain unsupported or conflicting findings")
        return self


@dataclass(frozen=True)
class ReviewGeneration:
    output: ReviewerOutput
    invocations: list[HermesInvocation]
    repair_count: int


class Reviewer(Protocol):
    async def review(
        self,
        *,
        report: dict[str, Any],
        evidence: list[dict[str, Any]],
        allow_additional_search: bool,
    ) -> ReviewGeneration: ...


class ReviewerOutputError(ValueError):
    pass


class HermesReviewer:
    def __init__(
        self,
        runner: AgentRunner,
        profile: str,
        model: str | None = None,
        max_repairs: int = 1,
    ) -> None:
        self.runner = runner
        self.profile = profile
        self.model = model
        self.max_repairs = max_repairs

    async def review(
        self,
        *,
        report: dict[str, Any],
        evidence: list[dict[str, Any]],
        allow_additional_search: bool,
    ) -> ReviewGeneration:
        prompt = self._prompt(report, evidence, allow_additional_search)
        invocations: list[HermesInvocation] = []
        previous = ""
        last_error = ""
        for attempt in range(self.max_repairs + 1):
            current_prompt = prompt
            if attempt:
                current_prompt += (
                    "\n\nYour previous JSON failed deterministic validation. Return corrected JSON "
                    f"only.\nValidation error: {last_error}\nPrevious output:\n{previous}"
                )
            invocation = await self.runner.run(self.profile, current_prompt, self.model)
            invocations.append(invocation)
            previous = invocation.stdout
            try:
                output = ReviewerOutput.model_validate(extract_json(previous))
                self._validate_references(output, report, evidence, allow_additional_search)
                return ReviewGeneration(output, invocations, attempt)
            except ValueError as exc:
                last_error = str(exc)
        raise ReviewerOutputError(f"Reviewer schema repair failed: {last_error}")

    @staticmethod
    def _validate_references(
        output: ReviewerOutput,
        report: dict[str, Any],
        evidence: list[dict[str, Any]],
        allow_additional_search: bool,
    ) -> None:
        claim_ids = {
            str(item["claim_id"])
            for item in report.get("claims", [])
            if isinstance(item, dict) and item.get("claim_id")
        }
        evidence_ids = {
            str(item["evidence_id"])
            for item in evidence
            if isinstance(item, dict) and item.get("evidence_id")
        }
        for review in output.claim_reviews:
            if review.claim_id not in claim_ids:
                raise ReviewerOutputError(f"unknown claim_id: {review.claim_id}")
            unknown = set(review.evidence_ids) - evidence_ids
            if unknown:
                raise ReviewerOutputError(f"unknown evidence IDs: {sorted(unknown)}")
        for conflict in output.conflicts:
            unknown_claims = set(conflict.claim_ids) - claim_ids
            unknown_evidence = set(conflict.evidence_ids) - evidence_ids
            if unknown_claims or unknown_evidence:
                raise ReviewerOutputError("conflict references IDs outside this run")
        if output.additional_search_requests and not allow_additional_search:
            raise ReviewerOutputError("additional-search budget has already been used")
        for request in output.additional_search_requests:
            if request.tool_id not in TOOL_REGISTRY:
                raise ReviewerOutputError(
                    f"tool is not allowed for supplemental search: {request.tool_id}"
                )
            request.arguments = (
                TOOL_REGISTRY[request.tool_id]
                .arguments_model.model_validate(request.arguments)
                .model_dump(mode="json", exclude_none=True)
            )

    @staticmethod
    def _prompt(
        report: dict[str, Any],
        evidence: list[dict[str, Any]],
        allow_additional_search: bool,
    ) -> str:
        tools = {
            tool_id: spec.arguments_model.model_json_schema()
            for tool_id, spec in TOOL_REGISTRY.items()
        }
        return (
            "You are the DrugTrace Reviewer. Check whether every factual claim is supported by "
            "its cited evidence, whether citations are semantically relevant, whether opposing "
            "evidence was omitted, whether correlation was overstated as causation, and whether "
            "evidence is stale. Use only claim_id and evidence_id values present below. Never "
            "invent URLs, PMIDs, NCT IDs, ChEMBL IDs, or database identifiers. Return one JSON "
            "object matching reviewer_schema and no prose. A PASS may not contain unsupported or "
            "conflicting findings. Supplemental requests may use only allowed_tools and must be "
            "strictly necessary.\n\n"
            f"allow_additional_search={json.dumps(allow_additional_search)}\n"
            f"report={json.dumps(report, ensure_ascii=False)}\n"
            f"evidence={json.dumps(evidence, ensure_ascii=False)}\n"
            f"allowed_tools={json.dumps(tools, ensure_ascii=False)}\n"
            f"reviewer_schema={json.dumps(ReviewerOutput.model_json_schema(), ensure_ascii=False)}"
        )
