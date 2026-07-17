from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from drugtrace.models import RunStatus


class RunCreate(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    query_type: Literal["auto", "disease", "target"] = "auto"
    research_focus: list[
        Literal["disease_association", "drugs", "clinical_trials", "literature"]
    ] = Field(
        default_factory=lambda: ["disease_association", "drugs", "clinical_trials", "literature"]
    )
    cache_mode: Literal["live_preferred", "live_only", "replay_only"] = "live_preferred"


class RunRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    query: str
    query_type: str
    research_focus: list[str]
    cache_mode: str
    status: RunStatus
    last_error: str | None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None
    plan: dict[str, Any] = Field(validation_alias="plan_json")
    resolved_entity: dict[str, Any] = Field(validation_alias="resolved_entity_json")
    planner_repair_count: int
    tool_call_budget: int
    tool_calls_used: int
    supplemental_searches_used: int


class RunAccepted(BaseModel):
    run_id: str
    status: RunStatus


class ReportRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    run_id: str
    report_json: dict[str, Any]
    markdown: str
    html: str
    created_at: datetime


class EvidenceRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    evidence_id: str = Field(validation_alias="id")
    source: str
    source_record_id: str
    source_url: str
    evidence_type: str
    subject: str
    predicate: str
    object: str
    title: str
    summary: str
    published_at: datetime | None
    source_updated_at: datetime | None
    retrieved_at: datetime
    raw_artifact_id: str
    raw_sha256: str
    tool_call_id: str


class ApprovalRequest(BaseModel):
    action: Literal["ACCEPT", "EDIT", "REJECT", "REQUEST_MORE_EVIDENCE"]
    claim_id: str | None = None
    edited_text: str | None = None
    note: str | None = None
    operator: str = Field(default="local-user", min_length=1, max_length=200)
    objective: str | None = Field(default=None, max_length=500)
    tool_id: str | None = None
    arguments: dict[str, Any] | None = None

    @model_validator(mode="after")
    def action_fields(self) -> ApprovalRequest:
        if self.action == "EDIT" and (not self.claim_id or not self.edited_text):
            raise ValueError("EDIT requires claim_id and edited_text")
        if self.action == "REJECT" and not self.claim_id:
            raise ValueError("REJECT requires claim_id")
        if self.action == "REQUEST_MORE_EVIDENCE" and (not self.tool_id or self.arguments is None):
            raise ValueError("REQUEST_MORE_EVIDENCE requires tool_id and arguments")
        return self


class ToolInvokeRequest(BaseModel):
    run_id: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolInvokeResponse(BaseModel):
    tool_call_id: str
    tool_id: str
    replayed: bool = False
    cache_hit: bool = False
    raw_sha256: str
    tooluniverse_version: str
    data: list[dict[str, Any]] = Field(default_factory=lambda: [])
