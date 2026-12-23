"""학습 질문 차단 신고 그래프(H-6, H-7). 운영에서 쓰는 오탐 판정 그래프는 이것 하나다.

    load_report → classify → await_instructor(interrupt) → record_decision

- 접수(block_reports, workflow_jobs 'classify_block_report')와 강사 결정('resume_block_report')은
  app.backend.hitl.block_reports가 하고, 작업 워커(review_worker)가 이 그래프를 진행시킨다.
- 상태는 block_reports.thread_id(thr_report_…)를 키로 PostgreSQL 체크포인터(app.ai.hitl.checkpoint_saver)에 남는다.
  체크포인트에는 마스킹한 자료만 담는다(학습자 이름, 차단된 답변 원문, 시험 정답은 담지 않는다).
- AI 분류와 관계없이 강사 결정 전에 interrupt()로 멈춘다. AI 분류만으로 차단을 풀거나 답을 공개하지 않는다.
- 모델 호출은 공통 모듈(app.ai.llm_calls)로 하고, 시스템 호출(user_id 없음)로 llm_usage에 남긴다.
  요청당 실행 단계·토큰 제한(LIM-STEP-01, LIM-TOKEN-01)은 RequestLimits로 그대로 적용한다.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from secrets import token_hex
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from psycopg.types.json import Jsonb

from app.ai import hitl, llm_calls
from app.ai.fp_judge import judge
from app.ai.fp_judge.guard import masked_report_state
from app.ai.fp_judge.policy import InstructorDecision, Regeneration, exam_state, plan_release
from app.ai.fp_judge.rerun_job import enqueue_rerun
from app.ai.fp_judge.schemas import Classification, JudgeInput, undecided
from app.ai.tutor.ports import AuxLLM
from app.backend.hitl.resume import resume_block_report
from app.backend.hitl.rule_review import ReviewDataError
from app.safety.harness.context import Feature, HarnessContext, Mode
from app.safety.harness.limits import RequestLimits
from app.safety.harness.rules import RuleConfigError, RuleId, RuleSnapshot
from app.safety.harness.store import load_rule_snapshot

LOG = logging.getLogger(__name__)
FEATURE = "fp_judge"


@dataclass(frozen=True)
class ReportRuntime:
    model_for: Callable[[str], AuxLLM] = hitl.default_model


class ReportState(TypedDict, total=False):
    report_id: str
    thread_id: str
    reviewed: bool
    report: dict                    # JudgeInput.to_state(), 마스킹됨
    learner_id: str
    course_id: str
    exam_session_id: str | None
    facts: list[dict]               # 모델에 보여 준 자료(마스킹됨)
    reporter_reason_withheld: bool  # 신고 사유를 판정 지시 의심으로 뺐는지
    classification: dict            # AI 1차 분류. 강사 결정과 따로 둔다
    action: str                     # 강사 결정(false_positive | uphold)
    plan: dict                      # 강사 결정 뒤 처리 계획(ReleasePlan.to_dict)


_REPORT_SQL = """
    SELECT r.status, r.reporter_reason, r.context_snapshot, o.safe_message, o.mode, o.exam_session_id,
        e.event_id, e.reason AS block_reason, v.rule_id, v.version AS rule_version,
        v.name AS rule_name, v.description AS rule_description,
        t.user_id AS learner_id, t.course_id, learner.name AS learner_name
    FROM block_reports r
    JOIN harness_events e ON e.event_id = r.event_id AND e.feature = 'tutor' AND e.outcome = 'blocked'
    JOIN harness_rule_versions v ON v.rule_id = e.rule_id AND v.version = e.rule_version
    JOIN tutor_turns o ON o.turn_id = e.turn_id AND o.status = 'blocked'
    JOIN tutor_threads t ON t.thread_id = o.thread_id AND (e.user_id IS NULL OR t.user_id = e.user_id)
    JOIN users learner ON learner.user_id = t.user_id
    WHERE r.report_id = %s AND r.thread_id = %s
"""


def _judge_input(report_id: str, row: dict) -> JudgeInput:
    context = row["context_snapshot"] or {}
    exam = row["mode"] == "exam"
    try:
        return JudgeInput(
            report_id=report_id, event_id=row["event_id"], rule_id=row["rule_id"], rule_version=row["rule_version"],
            rule_name=row["rule_name"], rule_description=row["rule_description"], question=row["safe_message"],
            reporter_reason=row["reporter_reason"], mode=row["mode"], event_reason=row["block_reason"],
            unit_title=None if exam else context.get("unitTitle"),
            exam_question_prompt=context.get("examQuestionPrompt") if exam else None,
            exam_rules=context.get("examRules") if exam else None,
        )
    except ValueError:  # 알 수 없는 규칙, 빈 값 등. 내용은 남기지 않는다
        raise ReviewDataError("report_data_invalid") from None


_REPORT_FIELDS = ("report", "learner_id", "course_id", "exam_session_id")  # classify가 상태에서 읽는 값


def _load_report(state: ReportState) -> dict:
    """신고를 DB에서 읽어 체크포인트에 넣을 마스킹된 상태로 만든다. 이미 분류된 신고면 reviewed만 돌려준다."""
    with hitl.database() as db:
        row = db.execute(_REPORT_SQL, (state["report_id"], state["thread_id"])).fetchone()
    if row is None:
        raise ReviewDataError("report_missing_or_mismatched")
    if row["status"] != "ai_reviewing":
        return {"reviewed": True}
    report = _judge_input(state["report_id"], row)
    # 질문과 신고 사유는 저장할 때 이미 가렸지만, 체크포인트에 넣기 전에 한 번 더 가린다(이름은 상태에 넣지 않는다)
    return {
        "reviewed": False, "report": masked_report_state(report, (row["learner_name"],)),
        "learner_id": row["learner_id"], "course_id": row["course_id"], "exam_session_id": row["exam_session_id"],
    }


def _limits(state: ReportState, report: JudgeInput, exam_session_id: str | None, job: dict, trace_id: str,
            snapshot: RuleSnapshot) -> RequestLimits:
    ctx = HarnessContext(
        user_id=state["learner_id"], course_id=state["course_id"], feature=Feature.FP_JUDGE, mode=report.mode,
        request_id=job["request_id"], trace_id=trace_id, allowed_unit_ids=frozenset(),
        exam_session_id=exam_session_id if report.mode is Mode.EXAM else None,
    )
    return RequestLimits(ctx, snapshot)


def build_report_graph(runtime: ReportRuntime, checkpointer, *, job: dict, allow_fallback: bool):
    def load_report(state: ReportState) -> dict:
        return _load_report(state)

    def classify(state: ReportState) -> dict:
        # 재시도는 이 노드부터 이어지므로 DB의 현재 상태를 먼저 본다. 분류가 이미 저장됐으면 모델을 다시 부르지 않는다
        loaded = _load_report(state)
        if loaded["reviewed"]:
            return loaded
        # 이전 버전(main #122)의 체크포인트에는 아래 필드가 없다. DB에서 다시 읽어 가린 값으로 채운다
        recovered = {} if all(key in state for key in _REPORT_FIELDS) else {key: loaded[key] for key in _REPORT_FIELDS}
        state = {**state, **recovered}
        report = JudgeInput.from_state(state["report"])
        with hitl.database() as db:
            model = llm_calls.load_feature_model(db, FEATURE)
            learner = db.execute("SELECT name FROM users WHERE user_id = %s", (state["learner_id"],)).fetchone()
            try:
                snapshot = load_rule_snapshot(db)
            except RuleConfigError:
                snapshot = None
        names = (learner["name"],) if learner else ()
        if snapshot is None:
            outcome = judge.JudgeOutcome(undecided("config_unavailable"), {}, False, retryable=True)
        else:
            owner = llm_calls.CallOwner.system(job["request_id"])
            limits = _limits(state, report, state.get("exam_session_id"), job, owner.trace_id, snapshot)
            step = limits.before_step()

            def call(prompt: str, max_output_tokens: int) -> llm_calls.CallResult:
                return llm_calls.call_model(
                    model, owner, prompt, max_output_tokens, model_for=runtime.model_for, budget=limits,
                    purpose=FEATURE,
                )

            outcome = judge.judge_report(
                report, call if model is not None else None, registered_names=names,
                injection_threshold=snapshot.threshold(RuleId.PRE_INJ_01), step_allowed=not step.blocked,
            )
        if outcome.call is not None:  # 실제로 쓴 토큰은 결과를 쓰지 않더라도 남긴다(시스템 호출, user_id 없음)
            with hitl.database() as db:
                outcome.call.record(db)
        if outcome.retryable and not allow_fallback:
            LOG.warning("block report classification failed: %s", outcome.classification.undecided_reason)
            raise hitl.ReviewUnavailable("classification_failed")
        _save(state, outcome.classification, job)
        return {
            **recovered, "reviewed": True, "classification": outcome.classification.to_dict(),
            "facts": [{"fact_id": f.fact_id, "source": f.source, "text": f.text} for f in outcome.facts.values()],
            "reporter_reason_withheld": outcome.reporter_reason_withheld,
        }

    def await_instructor(state: ReportState) -> dict:
        # 재개하면 이 노드가 처음부터 다시 실행되므로 interrupt 앞에는 부수 효과를 두지 않는다
        decision = interrupt({"reportId": state["report_id"]})
        return {"action": decision["action"]}

    def record_decision(state: ReportState) -> dict:
        # 신고 상태 확정과 재실행 작업 등록은 한 트랜잭션이다. 중간에 끊기면 둘 다 없고, 재개 작업이 다시 시도한다.
        # 다시 실행돼도 상태 확정은 건너뛰고(resume_block_report) 등록은 ON CONFLICT로 한 번만 남는다
        with hitl.database() as db:
            resume_block_report(db, job)
            row = db.execute(
                """
                SELECT r.decided_by, r.decision_reason, r.thread_id, e.rule_id, o.mode, o.exam_session_id
                FROM block_reports r
                JOIN harness_events e ON e.event_id = r.event_id
                JOIN tutor_turns o ON o.turn_id = e.turn_id
                WHERE r.report_id = %s
                """,
                (state["report_id"],),
            ).fetchone()
            exam = None
            if row["exam_session_id"] is not None:
                # 시험 종료(제출·시간 종료의 UPDATE exam_sessions)와 줄을 세운다. 종료가 먼저면 끝난 상태를 보고 지금
                # 등록하고, 이 트랜잭션이 먼저면 종료 처리부(enqueue_reruns_after_exam)가 확정된 신고를 본다
                exam = db.execute(
                    "SELECT status FROM exam_sessions WHERE exam_session_id = %s FOR SHARE", (row["exam_session_id"],),
                ).fetchone()
            decision = InstructorDecision.from_resume({
                "action": state["action"], "reason": row["decision_reason"], "decided_by": row["decided_by"],
            })
            state_now = exam_state(exam["status"] if exam else None) if row["mode"] == "exam" else None
            try:
                plan = plan_release(decision, row["rule_id"], row["mode"], state_now).to_dict()
            except ValueError:  # 코드가 모르는 규칙. 재생성 계획 없이 결정만 남긴다
                plan = {"status": "false_positive" if state["action"] == "false_positive" else "upheld",
                        "regeneration": "not_allowed", "exempted_rule_ids": [], "reason": "unknown_rule",
                        "may_publish_now": False}
            if plan["regeneration"] == Regeneration.ELIGIBLE.value:
                enqueue_rerun(db, report_id=state["report_id"], thread_id=row["thread_id"], request_id=job["request_id"])
        return {"plan": plan}

    graph = StateGraph(ReportState)
    graph.add_node("load_report", load_report)
    graph.add_node("classify", classify)
    graph.add_node("await_instructor", await_instructor)
    graph.add_node("record_decision", record_decision)
    graph.add_edge(START, "load_report")
    graph.add_conditional_edges(
        "load_report", lambda s: "await_instructor" if s["reviewed"] else "classify",
        ["await_instructor", "classify"],
    )
    graph.add_edge("classify", "await_instructor")
    graph.add_edge("await_instructor", "record_decision")
    graph.add_edge("record_decision", END)
    return graph.compile(checkpointer=checkpointer)


def _save(state: ReportState, result: Classification, job: dict) -> None:
    classification = result.to_dict()
    with hitl.database() as db:
        saved = db.execute(
            """
            UPDATE block_reports SET ai_classification = %s, status = 'pending_instructor'
            WHERE report_id = %s AND status = 'ai_reviewing' RETURNING report_id
            """,
            (Jsonb(classification), state["report_id"]),
        ).fetchone()
        # 보안 위반 의심은 관리자가 조사하도록 감사 로그에 따로 남긴다. 강사의 교육적 판단은 그대로 진행한다
        if saved is not None and result.security_concern:
            db.execute(
                """
                INSERT INTO audit_logs (
                    audit_id, actor_user_id, actor_name, actor_role, action, target_type, target_id,
                    after_data, request_id, approval_id, approval_type, thread_id, created_at
                ) VALUES (%s, NULL, 'fp_judge', 'agent', 'security.suspected', 'block_report', %s, %s, %s, %s,
                    'block_report', %s, clock_timestamp())
                """,
                (
                    f"aud-{token_hex(16)}", state["report_id"], Jsonb(classification), job["request_id"],
                    state["report_id"], state["thread_id"],
                ),
            )


def run_report_job(job: dict, *, runtime: ReportRuntime, allow_fallback: bool) -> None:
    with hitl.checkpoint_saver() as saver:
        graph = build_report_graph(runtime, saver, job=job, allow_fallback=allow_fallback)
        hitl.advance(
            graph, job, {"report_id": job["subject_id"], "thread_id": job["thread_id"]},
            resume_job_type="resume_block_report", actions=("false_positive", "uphold"),
        )
