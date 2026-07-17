from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GoldenQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query_id: str
    query: str
    query_type: Literal["disease", "target"]
    relevant_evidence_ids: list[str] = Field(min_length=1)
    replay_top10: list[str] = Field(min_length=1, max_length=10)
    replay_latency_ms: int = Field(ge=0)


class ClaimEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    kind: Literal["supported", "unsourced", "conflict", "stale"]
    available_evidence_ids: list[str]
    cited_evidence_ids: list[str]
    reviewer_flagged: bool
    validator_decision: Literal["PASS", "REVIEW", "FAIL"]
    published: bool


class SchemaEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    first_pass: bool
    repair_attempted: bool
    repair_succeeded: bool


class RecoveryEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    fault: Literal["429", "500", "503", "timeout", "invalid_json", "worker_crash"]
    recovered: bool


class LlmAuditCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    token_recorded: bool
    model_recorded: bool
    latency_recorded: bool
    cost_recorded: bool


class EvaluationDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_version: str
    snapshot_at: datetime
    golden_queries: list[GoldenQuery] = Field(min_length=8, max_length=8)
    claim_cases: list[ClaimEvaluationCase] = Field(min_length=1)
    schema_cases: list[SchemaEvaluationCase] = Field(min_length=1)
    recovery_cases: list[RecoveryEvaluationCase] = Field(min_length=1)
    llm_audit_cases: list[LlmAuditCase] = Field(min_length=1)

    @model_validator(mode="after")
    def balanced_queries_and_claim_kinds(self) -> EvaluationDataset:
        types = [item.query_type for item in self.golden_queries]
        if types.count("disease") != 4 or types.count("target") != 4:
            raise ValueError("the dataset must contain four disease and four target queries")
        required = {"supported", "unsourced", "conflict", "stale"}
        if {item.kind for item in self.claim_cases} != required:
            raise ValueError("claim cases must cover supported, unsourced, conflict, and stale")
        return self


@dataclass(frozen=True)
class MetricResult:
    value: float
    sample_size: int
    threshold: float
    unit: Literal["ratio", "milliseconds"]
    direction: Literal["at_least", "at_most"]

    @property
    def passed(self) -> bool:
        if self.direction == "at_least":
            return self.value >= self.threshold
        return self.value <= self.threshold

    def as_dict(self) -> dict[str, object]:
        return {
            "value": round(self.value, 6),
            "sample_size": self.sample_size,
            "threshold": self.threshold,
            "unit": self.unit,
            "direction": self.direction,
            "passed": self.passed,
        }


class ReplayEvaluator:
    def evaluate(self, dataset: EvaluationDataset) -> dict[str, object]:
        retrieval_scores = [
            len(set(query.relevant_evidence_ids).intersection(query.replay_top10))
            / len(set(query.relevant_evidence_ids))
            for query in dataset.golden_queries
        ]
        citation_correct = [
            bool(case.cited_evidence_ids)
            and set(case.cited_evidence_ids).issubset(case.available_evidence_ids)
            for case in dataset.claim_cases
        ]
        published = [case for case in dataset.claim_cases if case.published]
        published_unsourced = [case for case in published if not case.cited_evidence_ids]
        unsourced = [case for case in dataset.claim_cases if case.kind == "unsourced"]
        first_pass = [case.first_pass for case in dataset.schema_cases]
        repairs = [case for case in dataset.schema_cases if case.repair_attempted]
        transient = [case for case in dataset.recovery_cases if case.fault != "worker_crash"]
        crashes = [case for case in dataset.recovery_cases if case.fault == "worker_crash"]
        audits = [
            case.token_recorded
            and case.model_recorded
            and case.latency_recorded
            and case.cost_recorded
            for case in dataset.llm_audit_cases
        ]
        latencies = sorted(query.replay_latency_ms for query in dataset.golden_queries)
        p95 = latencies[max(0, math.ceil(len(latencies) * 0.95) - 1)]

        metrics = {
            "citation_accuracy": MetricResult(
                sum(citation_correct) / len(citation_correct),
                len(citation_correct),
                0.90,
                "ratio",
                "at_least",
            ),
            "unsourced_published_claim_rate": MetricResult(
                len(published_unsourced) / len(published),
                len(published),
                0.05,
                "ratio",
                "at_most",
            ),
            "retrieval_recall_at_10": MetricResult(
                sum(retrieval_scores) / len(retrieval_scores),
                len(retrieval_scores),
                0.80,
                "ratio",
                "at_least",
            ),
            "reviewer_unsourced_recall": MetricResult(
                sum(case.reviewer_flagged for case in unsourced) / len(unsourced),
                len(unsourced),
                0.90,
                "ratio",
                "at_least",
            ),
            "schema_first_pass_rate": MetricResult(
                sum(first_pass) / len(first_pass),
                len(first_pass),
                0.90,
                "ratio",
                "at_least",
            ),
            "schema_repair_success_rate": MetricResult(
                sum(case.repair_succeeded for case in repairs) / len(repairs),
                len(repairs),
                0.95,
                "ratio",
                "at_least",
            ),
            "replay_latency_p95_ms": MetricResult(
                float(p95),
                len(latencies),
                20_000,
                "milliseconds",
                "at_most",
            ),
            "transient_fault_recovery_rate": MetricResult(
                sum(case.recovered for case in transient) / len(transient),
                len(transient),
                0.80,
                "ratio",
                "at_least",
            ),
            "worker_crash_recovery_rate": MetricResult(
                sum(case.recovered for case in crashes) / len(crashes),
                len(crashes),
                1.0,
                "ratio",
                "at_least",
            ),
            "llm_audit_completeness": MetricResult(
                sum(audits) / len(audits),
                len(audits),
                1.0,
                "ratio",
                "at_least",
            ),
        }
        serialized = {name: result.as_dict() for name, result in metrics.items()}
        return {
            "dataset_version": dataset.dataset_version,
            "snapshot_at": dataset.snapshot_at.isoformat(),
            "mode": "replay",
            "external_api_calls": 0,
            "passed": all(result.passed for result in metrics.values()),
            "metrics": serialized,
        }

    @staticmethod
    def markdown(report: dict[str, object]) -> str:
        metrics = report["metrics"]
        assert isinstance(metrics, dict)
        lines = [
            "# DrugTrace Day 6 Replay Evaluation",
            "",
            f"- Dataset: `{report['dataset_version']}`",
            f"- Snapshot: `{report['snapshot_at']}`",
            f"- External API calls: `{report['external_api_calls']}`",
            f"- Overall gate: **{'PASS' if report['passed'] else 'FAIL'}**",
            "",
            "| Metric | Value | Samples | Target | Result |",
            "|---|---:|---:|---:|:---:|",
        ]
        for name, raw in metrics.items():
            assert isinstance(raw, dict)
            value = float(raw["value"])
            threshold = float(raw["threshold"])
            unit = raw["unit"]
            if unit == "ratio":
                value_text = f"{value:.1%}"
                threshold_text = f"{threshold:.1%}"
            else:
                value_text = f"{value:.0f} ms"
                threshold_text = f"{threshold:.0f} ms"
            comparison = "≥" if raw["direction"] == "at_least" else "≤"
            lines.append(
                f"| `{name}` | {value_text} | {raw['sample_size']} | "
                f"{comparison} {threshold_text} | {'PASS' if raw['passed'] else 'FAIL'} |"
            )
        lines.extend(
            [
                "",
                "This report is generated entirely from committed Replay snapshots and labels.",
                "",
            ]
        )
        return "\n".join(lines)


def load_dataset(path: Path) -> EvaluationDataset:
    return EvaluationDataset.model_validate_json(path.read_text(encoding="utf-8"))


def write_report(dataset_path: Path, json_path: Path, markdown_path: Path) -> dict[str, object]:
    report = ReplayEvaluator().evaluate(load_dataset(dataset_path))
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(ReplayEvaluator.markdown(report), encoding="utf-8")
    return report
