from __future__ import annotations

import asyncio
import json
from pathlib import Path

from drugtrace.gateway_service import ToolUniverseBackend
from drugtrace.gateway_tools import TOOL_REGISTRY

QUERIES = {
    "get_target_disease_associations": {"target_id": "ENSG00000133703", "limit": 3},
    "search_clinical_trials": {"query": "KRAS G12C", "page_size": 3},
    "search_pubmed": {"query": "KRAS G12C", "limit": 3},
}


async def main() -> None:
    backend = ToolUniverseBackend(Path(".drugtrace-tooluniverse"))
    results: dict[str, object] = {}
    for tool_id, supplied in QUERIES.items():
        spec = TOOL_REGISTRY[tool_id]
        arguments = spec.arguments_model.model_validate(supplied).model_dump(
            mode="json", exclude_none=True
        )
        raw = await backend.execute(spec, arguments)
        evidence = spec.normalizer(raw, arguments)
        results[tool_id] = {
            "source": evidence[0].source if evidence else None,
            "evidence_count": len(evidence),
            "first_record_id": evidence[0].source_record_id if evidence else None,
        }
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
