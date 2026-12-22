from datetime import UTC, datetime, timedelta
from os import getenv
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote, urlsplit

from pydantic import AwareDatetime, BaseModel, Field, computed_field

from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError

Ratio = Annotated[float, Field(ge=0, le=1)]
Measurement = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0)]


class ModelComparison(BaseModel):
    modelId: str
    benchmark: str
    accuracy: Ratio | None = None
    latencyMs: Measurement | None = None
    costUsd: Measurement | None = None


class ModelEvalRow(BaseModel):
    model: str
    provider: Literal["bedrock", "openai"]
    promptVersion: str
    questions: Count
    accuracy: Ratio
    citationMatch: Ratio
    avgLatencyMs: Measurement
    p95LatencyMs: Measurement
    avgInputTokens: Measurement
    avgOutputTokens: Measurement
    costPer100Usd: Measurement
    blockRate: Ratio


class HarnessMetrics(BaseModel):
    accuracy: Ratio | None = None
    undecidedRate: Ratio | None = None
    falsePositiveRate: Ratio | None = None
    missRate: Ratio | None = None
    missedViolations: Count | None = None


class HarnessEvaluation(HarnessMetrics):
    sampleCount: Count


class HarnessEvalSummary(HarnessMetrics):
    totalEvents: Count = 0


class EvaluationResults(BaseModel):
    generatedAt: AwareDatetime
    modelComparisons: list[ModelComparison] = Field(default_factory=list)
    rows: list[ModelEvalRow] = Field(default_factory=list)
    harness: HarnessEvaluation | None = None


class AppealMetrics(BaseModel):
    processedCount: int
    correctedCount: int
    correctionRate: Ratio | None
    comparedCount: int
    agreementRate: Ratio | None

    @computed_field
    @property
    def processed(self) -> int:
        return self.processedCount

    @computed_field
    @property
    def aiInstructorAgreement(self) -> float | None:
        return self.agreementRate


class EvalDashboard(BaseModel):
    evaluationStatus: Literal["available", "unconfigured"]
    evaluation: EvaluationResults | None
    runAt: AwareDatetime | None
    rows: list[ModelEvalRow]
    harness: HarnessEvalSummary
    appeals: AppealMetrics


def read_eval_dashboard(db: AuthDatabase) -> EvalDashboard:
    path = getenv("LMS_EVAL_RESULTS_FILE")
    evaluation = None
    if path:
        try:
            with Path(path).open("rb") as source:
                payload = source.read(2_000_001)
            if len(payload) > 2_000_000:
                raise ValueError("evaluation artifact exceeds size limit")
            evaluation = EvaluationResults.model_validate_json(payload)
        except (OSError, ValueError):
            raise ApiError(503, "EVAL_RESULTS_UNAVAILABLE", "평가 결과를 읽을 수 없습니다.") from None

    row = db.execute(
        """
        SELECT count(*) AS "processedCount",
            count(*) FILTER (WHERE status = 'corrected') AS "correctedCount",
            count(*) FILTER (WHERE ai_suggested_score IS NOT NULL AND decision_score IS NOT NULL) AS "comparedCount",
            count(*) FILTER (WHERE ai_suggested_score = decision_score) AS agreed
        FROM appeals WHERE status IN ('corrected', 'maintained')
        """
    ).fetchone()
    processed, corrected, compared = row["processedCount"], row["correctedCount"], row["comparedCount"]
    harness = evaluation.harness if evaluation is not None else None
    return EvalDashboard(
        evaluationStatus="available" if evaluation is not None else "unconfigured",
        evaluation=evaluation,
        runAt=evaluation.generatedAt if evaluation is not None else None,
        rows=evaluation.rows if evaluation is not None else [],
        harness=HarnessEvalSummary(
            totalEvents=harness.sampleCount, **harness.model_dump(exclude={"sampleCount"}),
        ) if harness is not None else HarnessEvalSummary(),
        appeals=AppealMetrics(
            processedCount=processed, correctedCount=corrected, comparedCount=compared,
            correctionRate=corrected / processed if processed else None,
            agreementRate=row["agreed"] / compared if compared else None,
        ),
    )


class TraceSummary(BaseModel):
    request_id: str
    trace_id: str
    startedAt: datetime
    updatedAt: datetime
    eventCount: int
    grafanaUrl: str | None = None


class TraceEvent(BaseModel):
    kind: Literal["tutor_turn", "model_call", "harness_check", "audit"]
    name: str
    status: str | None
    createdAt: datetime
    durationMs: int | None


class TraceDetail(TraceSummary):
    events: list[TraceEvent]


def monitoring_url(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        target = urlsplit(value)
        if target.scheme in ("https", "http") and target.hostname and target.username is None:
            return value
    except ValueError:
        pass
    return None


def _grafana_trace_url(trace_id: str) -> str | None:
    template = getenv("LMS_GRAFANA_TRACE_URL_TEMPLATE")
    if template is None or "{trace_id}" not in template:
        return None
    return monitoring_url(template.replace("{trace_id}", quote(trace_id, safe="")))


# Trace IDs pair with request IDs because callers can supply their own request IDs.
# Project only structured metadata. Question, answer and audit payloads stay in their own APIs.
TRACE_EVENTS = """
    WITH filters AS (SELECT %s::text AS selected_request, %s::timestamptz AS since), events AS (
        SELECT request_id, trace_id, created_at, turn_id AS event_id,
            'tutor_turn' AS kind, mode AS name, status, NULL::integer AS duration_ms
        FROM tutor_turns, filters
        WHERE (selected_request IS NULL OR request_id = selected_request) AND created_at >= since
        UNION ALL
        SELECT request_id, trace_id, created_at, usage_id, 'model_call', model_id, NULL, latency_ms
        FROM llm_usage, filters
        WHERE (selected_request IS NULL OR request_id = selected_request) AND created_at >= since
        UNION ALL
        SELECT request_id, trace_id, created_at, event_id, 'harness_check', rule_id, outcome, NULL
        FROM harness_events, filters
        WHERE (selected_request IS NULL OR request_id = selected_request) AND created_at >= since
        UNION ALL
        SELECT request_id, trace_id, created_at, audit_id, 'audit', action, NULL, NULL
        FROM audit_logs, filters
        WHERE trace_id IS NOT NULL AND (selected_request IS NULL OR request_id = selected_request) AND created_at >= since
    ), summaries AS (
        SELECT request_id, trace_id, min(created_at) AS "startedAt",
            max(created_at) AS "updatedAt", count(*) AS "eventCount"
        FROM events GROUP BY request_id, trace_id
    )
"""


def read_traces(db: AuthDatabase, limit: int) -> list[TraceSummary]:
    rows = db.execute(
        TRACE_EVENTS + """
        SELECT * FROM summaries ORDER BY "updatedAt" DESC, request_id, trace_id LIMIT %s
        """,
        (None, datetime.now(UTC) - timedelta(days=7), limit),
    ).fetchall()
    return [TraceSummary.model_validate({**row, "grafanaUrl": _grafana_trace_url(row["trace_id"])}) for row in rows]


def read_trace(db: AuthDatabase, request_id: str, trace_id: str | None) -> TraceDetail:
    row = db.execute(
        TRACE_EVENTS + """
        , selected AS (
            SELECT * FROM summaries WHERE (%s::text IS NULL OR trace_id = %s)
            ORDER BY "updatedAt" DESC, trace_id LIMIT 1
        )
        SELECT s.*, (
            SELECT jsonb_agg(jsonb_build_object(
                'kind', e.kind, 'name', e.name, 'status', e.status, 'createdAt', e.created_at, 'durationMs', e.duration_ms
            ) ORDER BY e.created_at, e.kind, e.event_id)
            FROM events e WHERE e.request_id = s.request_id AND e.trace_id = s.trace_id
        ) AS events
        FROM selected s
        """,
        (request_id, "-infinity", trace_id, trace_id),
    ).fetchone()
    if row is None:
        raise ApiError(404, "NOT_FOUND", "요청 트레이스를 찾을 수 없습니다.")
    return TraceDetail.model_validate({**row, "grafanaUrl": _grafana_trace_url(row["trace_id"])})
