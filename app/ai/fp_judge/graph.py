"""학습 질문 차단 신고 그래프(H-7).

load_report → classify → await_instructor(interrupt) → record_decision

AI 분류와 관계없이 강사의 결정 전에 interrupt()로 멈춘다. 분류에 실패해도 강사는 검토할 수 있다('보류').
상태는 block_reports.thread_id를 키로 PostgreSQL 체크포인터에 남는다.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from secrets import token_hex
from time import monotonic
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from psycopg.types.json import Jsonb

from app.ai import hitl
from app.ai.fp_judge import judge
from app.ai.tutor.ports import AuxLLM
from app.backend.hitl.resume import resume_block_report
from app.backend.hitl.rule_review import ReviewDataError

LOG = logging.getLogger(__name__)
UNAVAILABLE_RATIONALE = "AI 분류를 사용할 수 없습니다. 담당 강사의 검토가 필요합니다."


@dataclass(frozen=True)
class ReportRuntime:
    model_for: Callable[[str], AuxLLM] = hitl.default_model


class ReportState(TypedDict, total=False):
    report_id: str
    thread_id: str
    reviewed: bool
    facts: dict
    action: str


def build_report_graph(runtime: ReportRuntime, checkpointer, *, job: dict, allow_fallback: bool):
    def load_report(state: ReportState) -> dict:
        with hitl.database() as db:
            row = db.execute(
                """
                SELECT r.status, r.reporter_reason, r.context_snapshot, o.safe_message, o.mode,
                    e.reason AS block_reason, v.rule_id, v.name AS rule_name, v.description AS rule_description
                FROM block_reports r
                JOIN harness_events e ON e.event_id = r.event_id AND e.feature = 'tutor' AND e.outcome = 'blocked'
                JOIN harness_rule_versions v ON v.rule_id = e.rule_id AND v.version = e.rule_version
                JOIN tutor_turns o ON o.turn_id = e.turn_id AND o.status = 'blocked'
                WHERE r.report_id = %s AND r.thread_id = %s
                """,
                (state["report_id"], state["thread_id"]),
            ).fetchone()
        if row is None:
            raise ReviewDataError("report_missing_or_mismatched")
        if row["status"] != "ai_reviewing":
            return {"reviewed": True}
        context = row["context_snapshot"]
        # 질문과 신고 사유는 저장할 때 이미 개인정보를 가렸다
        return {"reviewed": False, "facts": {
            "question": row["safe_message"],
            "reporter_reason": row["reporter_reason"],
            "mode": row["mode"],
            "unit": context.get("unitTitle"),
            "exam_question": context.get("examQuestionPrompt"),
            "exam_rules": context.get("examRules"),
            "rule": {"id": row["rule_id"], "name": row["rule_name"], "description": row["rule_description"]},
            "block_reason": row["block_reason"],
        }}

    def classify(state: ReportState) -> dict:
        with hitl.database() as db:
            model = hitl.feature_model(db, "fp_judge")
        result = judge.Judgement("undecided", UNAVAILABLE_RATIONALE, 0.0)
        if model is not None:
            started = monotonic()
            try:
                reply = judge.judge(runtime.model_for(model["model_id"]), state["facts"])
                hitl.record_usage("fp_judge", model, reply, job, int((monotonic() - started) * 1000))
                result = judge.parse_reply(reply)
            except Exception as exc:
                LOG.warning("block report classification failed: %s", type(exc).__name__)
                if not allow_fallback:
                    raise hitl.ReviewUnavailable("classification_failed") from None
        _save(state, result, job)
        return {"reviewed": True}

    def await_instructor(state: ReportState) -> dict:
        # 재개하면 이 노드가 처음부터 다시 실행되므로 interrupt 앞에는 부수 효과를 두지 않는다
        decision = interrupt({"reportId": state["report_id"]})
        return {"action": decision["action"]}

    def record_decision(state: ReportState) -> dict:
        with hitl.database() as db:
            resume_block_report(db, job)
        return {}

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


def _save(state: ReportState, result: judge.Judgement, job: dict) -> None:
    classification = {"label": result.label, "rationale": result.rationale, "confidence": result.confidence}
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
