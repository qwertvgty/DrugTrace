from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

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


class RunAccepted(BaseModel):
    run_id: str
    status: RunStatus


class ReportRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    run_id: str
    report_json: dict[str, Any]
    markdown: str
    created_at: datetime


class ApprovalRequest(BaseModel):
    action: Literal["ACCEPT", "EDIT", "REJECT", "REQUEST_MORE_EVIDENCE"]
    claim_id: str | None = None
    edited_text: str | None = None
    note: str | None = None


class ToolInvokeRequest(BaseModel):
    run_id: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolInvokeResponse(BaseModel):
    tool_call_id: str
    tool_id: str
    replayed: bool = False
    data: list[dict[str, Any]] = Field(default_factory=lambda: [])
