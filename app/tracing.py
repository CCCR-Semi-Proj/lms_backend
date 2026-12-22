"""OpenTelemetry 트레이스. OTEL_EXPORTER_OTLP_ENDPOINT가 있을 때만 켜지고, 없으면 span은 아무 일도 하지 않는다.

질문·답변·개인정보는 남기지 않는다. SQL은 값이 빠진 문장만, 예외는 실패 여부만 기록한다.
"""

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from secrets import token_hex
from typing import Any

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.propagate import set_global_textmap
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, ALWAYS_ON, ParentBased, Sampler, SamplingResult
from opentelemetry.trace import Span, SpanKind, Status

_tracer = trace.get_tracer("app")


class _RequestsOnly(Sampler):
    """HTTP 요청에서 시작한 것만 남긴다. 헬스체크의 DB 조회가 따로 트레이스로 쌓이지 않는다."""

    def should_sample(self, parent_context, trace_id, name, kind=None, attributes=None, links=None, trace_state=None) -> SamplingResult:
        sampler = ALWAYS_ON if kind is SpanKind.SERVER else ALWAYS_OFF
        return sampler.should_sample(parent_context, trace_id, name, kind, attributes, links, trace_state)

    def get_description(self) -> str:
        return "RequestsOnly"


class _WithoutErrorText(SpanExporter):
    """예외 메시지에는 입력값이 섞일 수 있어 실패 여부만 내보낸다."""

    def __init__(self, exporter: SpanExporter) -> None:
        self._exporter = exporter

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for item in spans:
            item._status = Status(item.status.status_code)  # 공개 API로는 끝난 span의 설명을 지울 수 없다
        return self._exporter.export(spans)

    def shutdown(self) -> None:
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._exporter.force_flush(timeout_millis)


def configure_tracing(app: FastAPI) -> None:
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip():
        return
    # 켤 때만 불러온다
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.instrumentation.psycopg import PsycopgInstrumentor

    # max_events=0: 예외 메시지와 스택(span event)을 남기지 않는다
    provider = TracerProvider(sampler=ParentBased(_RequestsOnly()), span_limits=SpanLimits(max_events=0))
    provider.add_span_processor(BatchSpanProcessor(_WithoutErrorText(OTLPSpanExporter())))
    trace.set_tracer_provider(provider)
    # 기본값(traceparent 포함) 대신 쓴다. 브라우저가 보낸 헤더로 trace_id가 정해지지 않게 한다
    set_global_textmap(W3CBaggagePropagator())
    PsycopgInstrumentor().instrument(tracer_provider=provider)
    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=provider, excluded_urls="/healthz?$,/readyz$,/metrics$", exclude_spans=["receive", "send"],
    )


@contextmanager
def span(name: str, **attributes: str | int) -> Iterator[Span]:
    with _tracer.start_as_current_span(name, attributes=attributes) as current:
        yield current


def record_tokens(current: Span, usage: Any) -> None:
    for attribute, field in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
        value = getattr(usage, field, None)
        if isinstance(value, int):
            current.set_attribute(f"gen_ai.usage.{attribute}", value)


def current_trace_id() -> str | None:
    context = trace.get_current_span().get_span_context()
    return trace.format_trace_id(context.trace_id) if context.is_valid else None


def new_trace_id() -> str:
    """DB에 남길 trace_id. 트레이스가 켜져 있으면 Grafana에서 찾을 수 있게 같은 ID를 쓴다."""
    return current_trace_id() or token_hex(16)
