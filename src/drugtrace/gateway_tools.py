from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ResolveEntityArguments(ToolArguments):
    query: str = Field(min_length=1, max_length=200)
    entity_type: Literal["auto", "target", "disease"] = "auto"
    limit: int = Field(default=5, ge=1, le=20)


class TargetArguments(ToolArguments):
    target_id: str = Field(min_length=1, max_length=100)
    limit: int = Field(default=20, ge=1, le=100)


class ClinicalTrialsArguments(ToolArguments):
    query: str | None = Field(default=None, min_length=1, max_length=500)
    condition: str | None = Field(default=None, min_length=1, max_length=300)
    intervention: str | None = Field(default=None, min_length=1, max_length=300)
    statuses: list[str] = Field(default_factory=list, max_length=10)
    page_size: int = Field(default=20, ge=1, le=100)

    @model_validator(mode="after")
    def query_or_filter(self) -> ClinicalTrialsArguments:
        if self.query is None and self.condition is None and self.intervention is None:
            raise ValueError("query, condition, or intervention is required")
        return self


class SearchArguments(ToolArguments):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=20, ge=1, le=100)


class PubMedSearchArguments(SearchArguments):
    sort: Literal["relevance", "date"] = "relevance"


class FetchPubMedArguments(ToolArguments):
    pmids: list[str] = Field(min_length=1, max_length=50)

    @field_validator("pmids")
    @classmethod
    def validate_pmids(cls, value: list[str]) -> list[str]:
        if any(not pmid.isdigit() for pmid in value):
            raise ValueError("pmids must contain numeric identifiers only")
        return list(dict.fromkeys(value))


class EvidenceDraft(BaseModel):
    source: str
    source_record_id: str
    source_url: str
    evidence_type: str
    subject: str
    predicate: str
    object: str
    title: str
    summary: str
    published_at: datetime | None = None
    source_updated_at: datetime | None = None


Normalizer = Callable[[dict[str, Any], dict[str, Any]], list[EvidenceDraft]]
ArgumentAdapter = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class ToolSpec:
    tool_id: str
    arguments_model: type[ToolArguments]
    tooluniverse_name: str
    ttl_seconds: int
    normalizer: Normalizer
    argument_adapter: ArgumentAdapter = lambda arguments: arguments


def _records(raw: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("data", "results", "items", "hits", "studies", "articles", "molecules", "rows"):
        value = raw.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    for key in (
        "data",
        "response",
        "search",
        "target",
        "associatedDiseases",
        "drugAndClinicalCandidates",
    ):
        value = raw.get(key)
        if isinstance(value, dict):
            nested = _records(value)
            if nested:
                return nested
    return [raw] if raw else []


def _text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return default


def _date(value: Any) -> datetime | None:
    text = _text(value)
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=parsed.tzinfo or UTC)
    except ValueError:
        try:
            return datetime.strptime(text[:10], "%Y-%m-%d").replace(tzinfo=UTC)
        except ValueError:
            return None


def _open_targets_entities(raw: dict[str, Any], args: dict[str, Any]) -> list[EvidenceDraft]:
    drafts = []
    for item in _records(raw):
        record_id = _text(item.get("id") or item.get("targetId") or item.get("diseaseId"))
        name = _text(item.get("name") or item.get("approvedSymbol") or item.get("label"), record_id)
        if not record_id:
            continue
        entity_path = "target" if record_id.startswith("ENSG") else "disease"
        drafts.append(
            EvidenceDraft(
                source="open_targets",
                source_record_id=record_id,
                source_url=f"https://platform.opentargets.org/{entity_path}/{record_id}",
                evidence_type="entity_resolution",
                subject=args["query"],
                predicate="resolves_to",
                object=name,
                title=f"Open Targets entity: {name}",
                summary=_text(item.get("description"), f"Resolved {args['query']} to {record_id}."),
            )
        )
    return drafts[: args["limit"]]


def _open_targets_associations(raw: dict[str, Any], args: dict[str, Any]) -> list[EvidenceDraft]:
    drafts = []
    for item in _records(raw):
        nested_disease = item.get("disease")
        disease = nested_disease if isinstance(nested_disease, dict) else item
        record_id = _text(disease.get("id") or item.get("diseaseId"))
        name = _text(disease.get("name") or item.get("diseaseName"), record_id)
        if not record_id:
            continue
        datasource_scores = item.get("datasourceScores")
        scores: list[float] = []
        if isinstance(datasource_scores, list):
            for entry in datasource_scores:
                score_value = entry.get("score") if isinstance(entry, dict) else None
                if isinstance(score_value, int | float):
                    scores.append(float(score_value))
        score = _text(
            item.get("score") or item.get("associationScore") or max(scores, default=None),
            "unreported",
        )
        drafts.append(
            EvidenceDraft(
                source="open_targets",
                source_record_id=f"{args['target_id']}:{record_id}",
                source_url=f"https://platform.opentargets.org/evidence/{args['target_id']}/{record_id}",
                evidence_type="target_disease_association",
                subject=args["target_id"],
                predicate="associated_with",
                object=name,
                title=f"{args['target_id']} – {name}",
                summary=f"Open Targets association score: {score}.",
                source_updated_at=_date(item.get("updatedAt")),
            )
        )
    return drafts[: args["limit"]]


def _known_drugs(raw: dict[str, Any], args: dict[str, Any]) -> list[EvidenceDraft]:
    drafts = []
    for item in _records(raw):
        nested_drug = item.get("drug")
        drug = nested_drug if isinstance(nested_drug, dict) else item
        drug_id = _text(drug.get("drugId") or drug.get("id") or drug.get("molecule_chembl_id"))
        name = _text(drug.get("prefName") or drug.get("name") or drug.get("drugName"), drug_id)
        if not drug_id:
            continue
        drafts.append(
            EvidenceDraft(
                source="open_targets",
                source_record_id=drug_id,
                source_url=f"https://platform.opentargets.org/drug/{drug_id}",
                evidence_type="known_drug",
                subject=args["target_id"],
                predicate="targeted_by",
                object=name,
                title=f"Known drug: {name}",
                summary=_text(
                    item.get("mechanismOfAction") or item.get("mechanism"),
                    "Known drug record from Open Targets.",
                ),
                source_updated_at=_date(item.get("updatedAt")),
            )
        )
    return drafts[: args["limit"]]


def _clinical_trials(raw: dict[str, Any], args: dict[str, Any]) -> list[EvidenceDraft]:
    drafts = []
    for item in _records(raw):
        nested_protocol = item.get("protocolSection")
        protocol = nested_protocol if isinstance(nested_protocol, dict) else {}
        identification = protocol.get("identificationModule", {})
        status = protocol.get("statusModule", {})
        conditions = protocol.get("conditionsModule", {})
        record_id = _text(
            item.get("nct_id")
            or item.get("nctId")
            or item.get("NCTId")
            or identification.get("nctId")
        )
        if not record_id:
            continue
        title = _text(
            item.get("brief_title") or item.get("briefTitle") or identification.get("briefTitle"),
            record_id,
        )
        overall_status = _text(
            item.get("status") or item.get("overallStatus") or status.get("overallStatus"),
            "UNKNOWN",
        )
        disease_values = item.get("conditions") or conditions.get("conditions", [])
        disease = ", ".join(map(str, disease_values)) if isinstance(disease_values, list) else ""
        drafts.append(
            EvidenceDraft(
                source="clinicaltrials_gov",
                source_record_id=record_id,
                source_url=f"https://clinicaltrials.gov/study/{record_id}",
                evidence_type="clinical_trial",
                subject=args.get("query")
                or args.get("condition")
                or args.get("intervention")
                or "",
                predicate="has_clinical_trial",
                object=record_id,
                title=title,
                summary=f"Status: {overall_status}. Conditions: {disease or 'not reported'}.",
                source_updated_at=_date(
                    status.get("studyFirstPostDateStruct", {}).get("date")
                    if isinstance(status.get("studyFirstPostDateStruct"), dict)
                    else None
                ),
            )
        )
    return drafts


def _pubmed(raw: dict[str, Any], args: dict[str, Any]) -> list[EvidenceDraft]:
    drafts = []
    for item in _records(raw):
        pmid = _text(item.get("pmid") or item.get("uid") or item.get("id"))
        if not pmid:
            continue
        title = _text(item.get("title"), f"PubMed article {pmid}")
        summary = _text(item.get("abstract") or item.get("summary"), title)
        drafts.append(
            EvidenceDraft(
                source="pubmed",
                source_record_id=pmid,
                source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                evidence_type="literature",
                subject=args.get("query") or ",".join(args.get("pmids", [])),
                predicate="supported_by_literature",
                object=pmid,
                title=title,
                summary=summary,
                published_at=_date(
                    item.get("pubdate")
                    or item.get("pub_date")
                    or item.get("published_at")
                    or item.get("date")
                ),
            )
        )
    return drafts


def _europe_pmc(raw: dict[str, Any], args: dict[str, Any]) -> list[EvidenceDraft]:
    drafts = []
    for item in _records(raw):
        record_id = _text(
            item.get("pmcid") or item.get("pmid") or item.get("article_id") or item.get("id")
        )
        if not record_id:
            continue
        article_type = "PMC" if record_id.startswith("PMC") else "MED"
        drafts.append(
            EvidenceDraft(
                source="europe_pmc",
                source_record_id=record_id,
                source_url=f"https://europepmc.org/article/{article_type}/{record_id}",
                evidence_type="literature",
                subject=args["query"],
                predicate="supported_by_literature",
                object=record_id,
                title=_text(item.get("title"), record_id),
                summary=_text(
                    item.get("abstractText") or item.get("abstract"),
                    "Europe PMC literature record.",
                ),
                published_at=_date(
                    item.get("firstPublicationDate") or item.get("pubYear") or item.get("year")
                ),
            )
        )
    return drafts


def _chembl(raw: dict[str, Any], args: dict[str, Any]) -> list[EvidenceDraft]:
    drafts = []
    for item in _records(raw):
        record_id = _text(item.get("molecule_chembl_id") or item.get("chembl_id") or item.get("id"))
        if not record_id:
            continue
        name = _text(item.get("pref_name") or item.get("name"), record_id)
        drafts.append(
            EvidenceDraft(
                source="chembl",
                source_record_id=record_id,
                source_url=f"https://www.ebi.ac.uk/chembl/explore/compound/{record_id}",
                evidence_type="chemical_compound",
                subject=args["query"],
                predicate="matches_compound",
                object=name,
                title=f"ChEMBL compound: {name}",
                summary=_text(item.get("description"), "ChEMBL compound record."),
            )
        )
    return drafts


def _resolve_args(arguments: dict[str, Any]) -> dict[str, Any]:
    entity_type = arguments["entity_type"]
    return {
        "queryString": arguments["query"],
        "entityNames": [] if entity_type == "auto" else [entity_type],
        "page": {"index": 0, "size": arguments["limit"]},
    }


def _target_args(arguments: dict[str, Any]) -> dict[str, Any]:
    return {"ensemblId": arguments["target_id"]}


def _clinical_args(arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in {
            "query": arguments.get("query"),
            "condition": arguments.get("condition"),
            "query_intr": arguments.get("intervention"),
            "filter_status": ",".join(arguments["statuses"]) or None,
            "page_size": arguments["page_size"],
        }.items()
        if value is not None
    }


def _pubmed_search_args(arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "query": arguments["query"],
        "limit": arguments["limit"],
        "sort": "pub_date" if arguments["sort"] == "date" else "relevance",
        "include_abstract": True,
    }


def _pubmed_fetch_args(arguments: dict[str, Any]) -> dict[str, Any]:
    return {"pmid": ",".join(arguments["pmids"])}


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "resolve_biomedical_entity": ToolSpec(
        "resolve_biomedical_entity",
        ResolveEntityArguments,
        "OpenTargets_multi_entity_search_by_query_string",
        86_400,
        _open_targets_entities,
        _resolve_args,
    ),
    "get_target_disease_associations": ToolSpec(
        "get_target_disease_associations",
        TargetArguments,
        "OpenTargets_get_diseases_phenotypes_by_target_ensembl",
        86_400,
        _open_targets_associations,
        _target_args,
    ),
    "get_known_drugs": ToolSpec(
        "get_known_drugs",
        TargetArguments,
        "OpenTargets_get_associated_drugs_by_target_ensemblID",
        86_400,
        _known_drugs,
        _target_args,
    ),
    "search_clinical_trials": ToolSpec(
        "search_clinical_trials",
        ClinicalTrialsArguments,
        "ClinicalTrials_search_studies",
        21_600,
        _clinical_trials,
        _clinical_args,
    ),
    "search_pubmed": ToolSpec(
        "search_pubmed",
        PubMedSearchArguments,
        "PubMed_search_articles",
        604_800,
        _pubmed,
        _pubmed_search_args,
    ),
    "fetch_pubmed_articles": ToolSpec(
        "fetch_pubmed_articles",
        FetchPubMedArguments,
        "PubMed_get_article",
        604_800,
        _pubmed,
        _pubmed_fetch_args,
    ),
    "search_europe_pmc": ToolSpec(
        "search_europe_pmc", SearchArguments, "EuropePMC_search_articles", 604_800, _europe_pmc
    ),
    "search_chembl": ToolSpec(
        "search_chembl", SearchArguments, "ChEMBL_search_molecules", 86_400, _chembl
    ),
}

TOOL_IDS = frozenset(TOOL_REGISTRY)
