from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy.ext.asyncio import AsyncEngine

if TYPE_CHECKING:
    from drugtrace.config import Settings
    from drugtrace.hermes import HermesInvocation

RUNS_TOTAL = Counter(
    "drugtrace_runs_total",
    "Run state transitions.",
    ("status",),
)
RUN_STAGE_SECONDS = Histogram(
    "drugtrace_run_stage_seconds",
    "Worker stage duration in seconds.",
    ("stage", "outcome"),
)
TOOL_CALLS_TOTAL = Counter(
    "drugtrace_tool_calls_total",
    "Restricted Gateway tool calls.",
    ("tool_id", "status", "replayed"),
)
TOOL_CALL_SECONDS = Histogram(
    "drugtrace_tool_call_seconds",
    "Restricted Gateway tool-call duration in seconds.",
    ("tool_id", "status"),
)
LLM_CALLS_TOTAL = Counter(
    "drugtrace_llm_calls_total",
    "Hermes LLM calls.",
    ("purpose", "profile", "model"),
)
LLM_TOKENS_TOTAL = Counter(
    "drugtrace_llm_tokens_total",
    "Hermes token usage.",
    ("purpose", "profile", "model", "direction"),
)
LLM_LATENCY_SECONDS = Histogram(
    "drugtrace_llm_latency_seconds",
    "Hermes invocation latency in seconds.",
    ("purpose", "profile", "model"),
)
LLM_COST_USD_TOTAL = Counter(
    "drugtrace_llm_cost_usd_total",
    "Estimated Hermes model cost in US dollars; zero when no price is configured.",
    ("purpose", "profile", "model"),
)

_configured_services: set[str] = set()


def configure_tracing(settings: Settings, service_name: str) -> None:
    if not settings.otel_enabled or service_name in _configured_services:
        return
    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: service_name}))
    provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(
                endpoint=settings.otel_exporter_otlp_endpoint,
                insecure=settings.otel_exporter_otlp_insecure,
            )
        )
    )
    # DrugTrace deploys each service in a separate process, so one provider is sufficient.
    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        trace.set_tracer_provider(provider)
    _configured_services.add(service_name)


def configure_telemetry(
    app: FastAPI,
    engine: AsyncEngine,
    settings: Settings,
    service_name: str,
) -> None:
    if not settings.otel_enabled:
        return
    if service_name not in _configured_services:
        configure_tracing(settings, service_name)
        SQLAlchemyInstrumentor().instrument(engine=engine.sync_engine)
    FastAPIInstrumentor.instrument_app(app)


def tracer(component: str) -> trace.Tracer:
    return trace.get_tracer(f"drugtrace.{component}")


def metrics_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST


def record_run_status(status: str) -> None:
    RUNS_TOTAL.labels(status=status).inc()


def record_stage(stage: str, outcome: str, started_at: float) -> None:
    RUN_STAGE_SECONDS.labels(stage=stage, outcome=outcome).observe(perf_counter() - started_at)


def record_tool_call(tool_id: str, status: str, replayed: bool, started_at: float) -> None:
    TOOL_CALLS_TOTAL.labels(
        tool_id=tool_id,
        status=status,
        replayed=str(replayed).lower(),
    ).inc()
    TOOL_CALL_SECONDS.labels(tool_id=tool_id, status=status).observe(perf_counter() - started_at)


def record_llm_call(
    purpose: str,
    invocation: HermesInvocation,
    *,
    estimated_cost_usd: float = 0.0,
) -> None:
    model = invocation.model or "unknown"
    labels: dict[str, Any] = {
        "purpose": purpose,
        "profile": invocation.profile,
        "model": model,
    }
    LLM_CALLS_TOTAL.labels(**labels).inc()
    LLM_TOKENS_TOTAL.labels(**labels, direction="input").inc(invocation.input_tokens)
    LLM_TOKENS_TOTAL.labels(**labels, direction="output").inc(invocation.output_tokens)
    LLM_LATENCY_SECONDS.labels(**labels).observe(invocation.duration_ms / 1000)
    LLM_COST_USD_TOTAL.labels(**labels).inc(max(0.0, estimated_cost_usd))
