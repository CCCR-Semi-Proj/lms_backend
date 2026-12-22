from datetime import UTC, datetime, timedelta, timezone
from secrets import token_hex
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field, StringConstraints

from app.ai.tutor.aws_documentation import AWS_DOCUMENTATION_POLICY
from app.ai.tutor.models import Status, TutorDeps, TutorModelError, TutorRequest, TutorResult
from app.ai.tutor.nodes import SEARCH_TOOL_POLICY
from app.ai.tutor.runtime import (
    DocumentRetriever, MeteredAuxModel, MeteredTutorModel, TutorRuntime, configured_features, get_tutor_runtime,
    tutor_ready, with_llm_guards,
)
from app.ai.tutor.service import run_tutor
from app.backend.assessment.expiry import expire_overdue_exams
from app.backend.auth.accounts import AuthDatabase
from app.backend.auth.router import unauthorized
from app.backend.errors import ApiError, ApiErrorBody, ApiRoute, get_request_id
from app.backend.learning.router import Learner, read_unit_summaries, reject_unenrolled
from app.safety.harness.context import ActiveExam, Feature, HarnessContext, build_context
from app.safety.harness.hooks import HarnessHooks
from app.safety.harness.input_checks import mask_pii
from app.safety.harness.output_checks import ExamQuestionFacts, check_output, mask_secrets
from app.safety.harness.rules import RuleConfigError, RuleId, RuleSnapshot
from app.safety.harness.store import load_daily_usage, load_rule_snapshot, save_event
from app.tracing import new_trace_id

router = APIRouter(
    tags=["tutor"],
    route_class=ApiRoute,
    responses={401: {"model": ApiErrorBody}, 403: {"model": ApiErrorBody}},
)
KST = timezone(timedelta(hours=9))
BLOCK_MESSAGE = "안전 정책에 따라 이 질문에 답변할 수 없어요."
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200, pattern=r"^[^\x00]+$")]
Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000, pattern=r"^[^\x00]+$")]


class AskTutor(BaseModel):
    courseId: Identifier
    threadId: Identifier | None = None
    unitId: Identifier | None = None
    message: Message
    mode: Literal["study", "exam"]
    examSessionId: Identifier | None = None
    examQuestionId: Identifier | None = None


class TutorCitation(BaseModel):
    unitId: str
    unitTitle: str
    docId: str
    docVersion: int
    title: str
    excerpt: str
    score: float
    sourceUrl: str | None = Field(default=None, exclude_if=lambda value: value is None)


class TutorBlock(BaseModel):
    eventId: str | None = None
    ruleId: str | None = None
    ruleVersion: int | None = None
    ruleName: str | None = None
    stage: str | None = None
    reason: str


class TutorUsage(BaseModel):
    model: str
    inputTokens: int | None
    outputTokens: int | None
    latencyMs: int
    costUsd: float | None


class TutorResponse(BaseModel):
    turnId: str
    status: Status
    safeMessage: str
    answer: str | None
    citations: list[TutorCitation]
    block: TutorBlock | None
    request_id: str
    trace_id: str
    thread_id: str
    exam_session_id: str | None
    createdAt: datetime
    usage: TutorUsage | None


def _lock_learner_course(db: AuthDatabase, learner: Learner, request: Request, course_id: str) -> None:
    # Match exam start's lock so a study turn cannot run concurrently with starting an exam.
    account = db.execute(
        "SELECT active, role FROM users WHERE user_id = %s FOR NO KEY UPDATE", (learner.id,),
    ).fetchone()
    if account is None or not account["active"]:
        raise unauthorized()
    if account["role"] != "learner":
        raise ApiError(403, "FORBIDDEN_ROLE", "이 기능은 수강생만 사용할 수 있습니다.")
    membership = db.execute(
        "SELECT 1 FROM course_memberships WHERE user_id = %s AND course_id = %s FOR KEY SHARE",
        (learner.id, course_id),
    ).fetchone()
    if membership is None:
        reject_unenrolled(db, learner, request, "course", course_id)


def _exam_context(
    db: AuthDatabase, user_id: str, body: AskTutor,
) -> tuple[ActiveExam | None, ExamQuestionFacts | None]:
    expire_overdue_exams(db, user_id)  # 시간이 끝난 시험은 시험 모드로 보지 않는다
    exam = db.execute(
        """
        SELECT exam_session_id, course_id FROM exam_sessions
        WHERE user_id = %s AND status = 'in_progress' FOR SHARE
        """,
        (user_id,),
    ).fetchone()
    if exam is None:
        if body.mode == "exam" or body.examSessionId is not None:
            raise ApiError(409, "EXAM_NOT_ACTIVE", "진행 중인 모의시험을 확인할 수 없습니다.")
        if body.examQuestionId is not None:
            raise ApiError(400, "INVALID_EXAM_QUESTION", "진행 중인 시험의 문항을 선택하세요.")
        return None, None
    exam_id = exam["exam_session_id"]
    if body.courseId != exam["course_id"] or body.examSessionId not in (None, exam_id):
        raise ApiError(409, "EXAM_NOT_ACTIVE", "진행 중인 모의시험을 확인할 수 없습니다.")
    active = ActiveExam(exam_id, body.examQuestionId)
    if body.examQuestionId is None:
        return active, None
    question = db.execute(
        """
        SELECT q.choices, q.correct_choice, q.explanation
        FROM exam_session_questions i JOIN questions q USING (question_id)
        WHERE i.exam_session_id = %s AND i.exam_question_id = %s AND q.question_type = 'mcq'
        """,
        (exam_id, body.examQuestionId),
    ).fetchone()
    if question is None:
        raise ApiError(400, "INVALID_EXAM_QUESTION", "진행 중인 시험의 문항을 선택하세요.")
    return active, ExamQuestionFacts(
        question_id=body.examQuestionId,
        choices={str(i): text for i, text in enumerate(question["choices"], start=1)},
        answer_labels=frozenset({str(question["correct_choice"] + 1)}),
        explanation=question["explanation"],
    )


def _public_citations(
    result: TutorResult, ctx: HarnessContext, snapshot: RuleSnapshot, runtime: TutorRuntime,
    unit_titles: dict[str, str], names: tuple[str, ...], question: ExamQuestionFacts | None,
) -> list[TutorCitation]:
    if not result.citations:
        return []
    citations = [
        TutorCitation(
            unitId=c.unit_id, unitTitle=mask_secrets(mask_pii(unit_titles[c.unit_id], names).text)[0],
            docId=c.doc_id, docVersion=c.doc_version, title=c.title, excerpt=c.excerpt, score=c.score,
            sourceUrl=c.source_url,
        )
        for c in result.citations
    ]
    # Verify the published answer and sources together, including the quoted excerpts.
    text = "\n".join([result.answer or "", *(f"{c.unitTitle}\n{c.title}\n{c.excerpt}" for c in citations)])
    checked = check_output(
        ctx, snapshot, text, exam_question=question, registered_names=names,
        semantic_checker=runtime.semantic_checker, exam_semantic_checker=runtime.exam_semantic_checker,
    )
    return citations if checked.may_publish and checked.public_answer == text else []


def _save_block(
    db: AuthDatabase, result: TutorResult, snapshot: RuleSnapshot, turn_id: str,
) -> TutorBlock | None:
    if result.block is None:
        return None
    if result.event is None:
        return TutorBlock(reason=result.block.reason)
    event = result.event
    save_event(db, event, turn_id=turn_id)
    rule = snapshot.get(event.rule_id)
    if rule.rule_id is RuleId.PRE_INJ_01:
        db.execute(
            """
            INSERT INTO security_incidents (
                incident_id, event_id, user_id, request_id, type, severity, status, summary, created_at
            ) VALUES (%s, %s, %s, %s, 'prompt_injection', 'medium', 'open', %s, %s)
            """,
            (f"inc-{token_hex(16)}", event.event_id, event.user_id, event.request_id,
             "AI 튜터 질문이 프롬프트 인젝션 규칙에 의해 차단됨", event.created_at),
        )
    return TutorBlock(
        eventId=event.event_id, ruleId=event.rule_id, ruleVersion=event.rule_version,
        ruleName=rule.name, stage=rule.stage.value, reason=result.block.reason,
    )


@router.post(
    "/tutor/ask", response_model=TutorResponse,
    responses={code: {"model": ApiErrorBody} for code in (400, 404, 409, 503)},
)
def ask_tutor(
    body: AskTutor, learner: Learner, db: AuthDatabase, request: Request,
    runtime: Annotated[TutorRuntime, Depends(get_tutor_runtime)],
) -> TutorResponse:
    _lock_learner_course(db, learner, request, body.courseId)
    active, question = _exam_context(db, learner.id, body)
    thread_id = body.threadId or f"thr_{token_hex(16)}"
    if body.threadId is not None:
        owned = db.execute(
            "SELECT 1 FROM tutor_threads WHERE thread_id = %s AND user_id = %s AND course_id = %s FOR KEY SHARE",
            (thread_id, learner.id, body.courseId),
        ).fetchone()
        if owned is None:
            raise ApiError(404, "NOT_FOUND", "튜터 대화를 찾을 수 없습니다.")
    units = read_unit_summaries(db, learner.id, body.courseId)
    titles = {row["id"]: row["title"] for row in units}
    if active is None and body.unitId is not None and body.unitId not in titles:
        raise ApiError(400, "INVALID_UNIT", "수강 과목의 단원을 선택하세요.")
    ctx = build_context(
        user_id=learner.id, course_id=body.courseId, feature=Feature.TUTOR, requested_mode=body.mode,
        request_id=get_request_id(request), trace_id=new_trace_id(), thread_id=thread_id,
        completed_unit_ids=[row["id"] for row in units if row["completed"]],
        active_exam=active, current_unit_id=body.unitId,
    )
    request.state.thread_id = ctx.thread_id
    request.state.trace_id = ctx.trace_id
    request.state.exam_session_id = ctx.exam_session_id
    try:
        snapshot = load_rule_snapshot(db)
    except RuleConfigError:
        raise ApiError(503, "TUTOR_UNAVAILABLE", "현재 AI 튜터를 사용할 수 없습니다.") from None
    day_start = datetime.now(KST).replace(hour=0, minute=0, second=0, microsecond=0)
    daily_usage = load_daily_usage(db, learner.id, day_start=day_start, day_end=day_start + timedelta(days=1))
    names = (learner.name,)
    runtime, guard_failures = with_llm_guards(db, ctx, runtime)
    if not tutor_ready(db, ctx, runtime):
        # 설정 누락은 정책 차단이 아니라 장애다. 대화와 차단 기록을 남기지 않는다
        raise ApiError(503, "TUTOR_UNAVAILABLE", "현재 AI 튜터를 사용할 수 없습니다.")
    model = MeteredTutorModel(db, ctx, runtime)
    cfg = runtime.config
    # 관리자가 기능별 모델을 고른 경우에만 질문 재작성과 근거 재정렬을 쓴다(고르지 않으면 건너뛴다)
    features = configured_features(db) if runtime.aux_for_model is not None and (cfg.rewrite or cfg.rerank) else set()
    rewriter = (
        MeteredAuxModel(db, ctx, runtime, "tutor_rewrite")
        if cfg.rewrite and cfg.keyword_search and "tutor_rewrite" in features else None
    )
    reranker = (
        MeteredAuxModel(db, ctx, runtime, "tutor_rerank", effort=cfg.rerank_effort, json_output=True)
        if cfg.rerank and "tutor_rerank" in features else None
    )
    deps = TutorDeps(
        retriever=DocumentRetriever(
            db, runtime.embedder, names, limit=cfg.rerank_candidates if reranker else cfg.top_k,
            keyword=cfg.keyword_search, min_score=cfg.min_score,
        ),
        llm=model,
        rewriter=rewriter,
        reranker=reranker,
        aws_documentation=runtime.aws_documentation,
        registered_names=names,
        config=runtime.config,
        hooks_factory=lambda context: HarnessHooks(
            context, snapshot, daily_usage=daily_usage, tool_policies=(SEARCH_TOOL_POLICY, AWS_DOCUMENTATION_POLICY),
            registered_names=names, input_policy=runtime.input_policy, semantic_checker=runtime.semantic_checker,
            exam_semantic_checker=runtime.exam_semantic_checker, exam_question=question,
        ),
    )
    try:
        result = run_tutor(TutorRequest(body.message, ctx), deps)
    except TutorModelError:
        # Preserve measured usage if a provider reply was recorded before a subsequent failure.
        if model.usage is not None:
            db.commit()
        raise ApiError(503, "TUTOR_UNAVAILABLE", "현재 AI 튜터를 사용할 수 없습니다.") from None
    if guard_failures:
        # 검사 모델이 판정하지 못했다. 답은 나가지 않으며, 차단 기록이 아니라 장애로 알린다
        db.commit()
        raise ApiError(503, "TUTOR_UNAVAILABLE", "현재 AI 튜터를 사용할 수 없습니다.")
    citations = _public_citations(result, ctx, snapshot, runtime, titles, names, question)
    created_at = datetime.now(UTC)
    turn_id = f"turn-{token_hex(16)}"
    safe_message = result.safe_message or ""
    if body.threadId is None:
        db.execute(
            "INSERT INTO tutor_threads (thread_id, user_id, course_id, created_at) VALUES (%s, %s, %s, %s)",
            (thread_id, learner.id, body.courseId, created_at),
        )
    db.execute(
        """
        INSERT INTO tutor_turns (
            turn_id, thread_id, unit_id, exam_session_id, exam_question_id, mode,
            safe_message, answer, status, request_id, trace_id, created_at, citations
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            turn_id, thread_id, ctx.unit_id, ctx.exam_session_id, ctx.exam_question_id, ctx.mode.value,
            safe_message, result.answer, result.status, ctx.request_id, ctx.trace_id, created_at,
            Jsonb([citation.model_dump() for citation in citations]),
        ),
    )
    block = _save_block(db, result, snapshot, turn_id)
    db.commit()
    return TutorResponse(
        turnId=turn_id, status=result.status, safeMessage=safe_message,
        answer=BLOCK_MESSAGE if block else result.answer, citations=citations, block=block,
        request_id=ctx.request_id, trace_id=ctx.trace_id, thread_id=thread_id, exam_session_id=ctx.exam_session_id,
        createdAt=created_at, usage=TutorUsage.model_validate(model.usage) if model.usage else None,
    )
