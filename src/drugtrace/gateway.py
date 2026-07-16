from __future__ import annotations

import uuid

from fastapi import Depends, FastAPI, Header, HTTPException

from drugtrace.config import get_settings
from drugtrace.schemas import ToolInvokeRequest, ToolInvokeResponse

TOOL_IDS = frozenset(
    {
        "resolve_biomedical_entity",
        "get_target_disease_associations",
        "get_known_drugs",
        "search_clinical_trials",
        "search_pubmed",
        "fetch_pubmed_articles",
        "search_europe_pmc",
        "search_chembl",
    }
)

app = FastAPI(title="DrugTrace Restricted Tool Gateway", version="0.1.0")


def authenticate(x_internal_token: str = Header(default="")) -> None:
    if x_internal_token != get_settings().gateway_token:
        raise HTTPException(status_code=401, detail="invalid internal token")


@app.get("/health")
async def health() -> dict[str, object]:
    return {"status": "ok", "service": "tool-gateway", "mode": "fake", "tools": sorted(TOOL_IDS)}


@app.post(
    "/internal/v1/tools/{tool_id}:invoke",
    response_model=ToolInvokeResponse,
    dependencies=[Depends(authenticate)],
)
async def invoke(tool_id: str, _: ToolInvokeRequest) -> ToolInvokeResponse:
    if tool_id not in TOOL_IDS:
        raise HTTPException(status_code=404, detail="tool is not allowlisted")
    return ToolInvokeResponse(tool_call_id=str(uuid.uuid4()), tool_id=tool_id, data=[])


@app.get("/internal/v1/tool-calls/{tool_call_id}", dependencies=[Depends(authenticate)])
async def tool_call(tool_call_id: str) -> dict[str, str]:
    return {"tool_call_id": tool_call_id, "status": "SUCCEEDED", "mode": "fake"}
