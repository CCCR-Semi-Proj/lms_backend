"""서술형 채점 이의신청 그래프.

load_appeal → retrieve_material → reevaluate → await_instructor(interrupt) → apply_correction | keep_score

- AI 재평가 결과와 관계없이 강사의 결정 전에 interrupt()로 멈춘다. 상태는 PostgreSQL 체크포인터에 남아
  다른 파드가 같은 thread_id로 이어 간다.
- 점수를 바꾸는 것은 정정 승인일 때 부르는 MCP 도구 하나뿐이다. 기존 점수 유지는 도구를 부르지 않는다.
- 노드마다 자기 트랜잭션으로 끝낸다. 중간에 죽으면 그 노드를 다시 실행해도 같은 결과가 되게 한다.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from time import monotonic
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from psycopg.types.json import Jsonb

from app.ai import hitl
from app.ai.appeal import mcp_client, reevaluate
from app.ai.rag.factory import create_embedder
from app.ai.settings import load_tutor_config
from app.ai.tutor.ports import AuxLLM
from app.ai.tutor.runtime import DocumentRetriever
from app.backend.hitl.resume import ResumeDataError, resume_appeal
from app.backend.hitl.rule_review import SENTENCE_BREAK, ReviewDataError, recommend_scores

LOG = logging.getLogger(__name__)
MATERIAL_LIMIT = 3
FALLBACK_NOTE = "AI 재평가를 사용할 수 없어 키워드 규칙으로 제안합니다. "


@dataclass(frozen=True)
class AppealRuntime:
    model_for: Callable[[str], AuxLLM] = hitl.default_model
    call_tool: Callable[[str, str, dict], dict] = mcp_client.call_tool


class AppealState(TypedDict, total=False):
    appeal_id: str
    thread_id: str
    reviewed: bool
    question: dict
    materials: list[dict]
    action: str


def _reader(db, appeal_id: str, thread_id: str) -> dict:
    """이의신청을 읽을 때 MCP에 쓸 사용자. 담당 강사를 쓰고, 배정 전이면 신청자 본인으로 읽는다."""
    row = db.execute(
        """
        SELECT p.status, a.user_id, u.course_id, u.unit_id, q.prompt, q.rubric,
            (SELECT m.user_id FROM course_memberships m JOIN users i USING (user_id)
             WHERE m.course_id = u.course_id AND i.role = 'instructor' AND i.active
             ORDER BY m.user_id LIMIT 1) AS instructor_id
        FROM appeals p
        JOIN quiz_attempts a ON a.attempt_id = p.attempt_id
        JOIN questions q ON q.question_id = a.question_id
        JOIN units u ON u.unit_id = q.unit_id
        WHERE p.appeal_id = %s AND p.thread_id = %s AND q.question_type = 'essay' AND a.answer IS NOT NULL
        """,
        (appeal_id, thread_id),
    ).fetchone()
    if row is None:
        raise ReviewDataError("appeal_missing_or_mismatched")
    return row


def build_appeal_graph(runtime: AppealRuntime, checkpointer, *, job: dict, allow_fallback: bool):
    def load_appeal(state: AppealState) -> dict:
        with hitl.database() as db:
            row = _reader(db, state["appeal_id"], state["thread_id"])
        if row["status"] != "ai_reviewing":  # 이미 재평가가 끝난 신청
            return {"reviewed": True}
        return {"reviewed": False, "question": {
            "courseId": row["course_id"], "unitId": row["unit_id"], "prompt": row["prompt"],
            "criteria": [
                # 모범 답안(acceptedAnswer)은 보내지 않는다. 근거 문구를 수강생도 보므로 새어 나갈 수 있다
                {key: item[key] for key in ("rubricId", "criterion", "points", "strict", "lenient") if key in item}
                for item in (row["rubric"] or [])
            ],
        }}

    def retrieve_material(state: AppealState) -> dict:
        question = state["question"]
        query = " ".join([question["prompt"], *(c.get("criterion", "") for c in question["criteria"])])
        try:
            config = load_tutor_config()
            with hitl.database() as db:
                names = tuple(r["name"] for r in db.execute("SELECT name FROM users").fetchall())
                chunks = DocumentRetriever(
                    db, create_embedder(), names, MATERIAL_LIMIT,
                    keyword=config.keyword_search, min_score=config.min_score,
                ).search(query=query, course_id=question["courseId"], unit_ids=[question["unitId"]])
        except Exception as exc:  # 자료 없이도 답안과 채점 기준으로 재평가할 수 있다
            LOG.warning("appeal material search failed: %s", type(exc).__name__)
            return {"materials": []}
        return {"materials": [{"title": c["title"], "text": c["text"]} for c in chunks]}

    def evaluate(state: AppealState) -> dict:
        appeal_id, thread_id = state["appeal_id"], state["thread_id"]
        with hitl.database() as db:
            row = _reader(db, appeal_id, thread_id)
            names = tuple(r["name"] for r in db.execute("SELECT name FROM users").fetchall())
            model = hitl.feature_model(db, "grader")
        # 답안과 채점 내역은 MCP로 조회한다. 비공개 채점 기준(인정 표현)은 서버에서만 읽는다
        attempt = runtime.call_tool(
            row["instructor_id"] or row["user_id"], "grade_get_appeal_attempt", {"appeal_id": appeal_id},
        )
        record = {
            "answer": attempt["answer"], "graded_items": attempt["gradedItems"], "rubric": row["rubric"],
            "total_score": Decimal(str(attempt["totalScore"])), "max_score": Decimal(str(attempt["maxScore"])),
        }
        rule_total, rule_items = recommend_scores(record)  # 채점 내역과 기준이 어긋나면 여기서 ReviewDataError

        total, items = rule_total, None
        if model is not None:
            sentences = [s for s in SENTENCE_BREAK.split(attempt["answer"].strip()) if s]
            prompt = reevaluate.build_prompt(
                question=state["question"]["prompt"], criteria=state["question"]["criteria"],
                sentences=sentences, reason=attempt["reason"], materials=state["materials"], names=names,
            )
            started = monotonic()
            try:
                reply = reevaluate.reevaluate(runtime.model_for(model["model_id"]), prompt)
                hitl.record_usage("grader", model, reply, job, int((monotonic() - started) * 1000))
                total, items = reevaluate.parse_reply(
                    reply, graded=attempt["gradedItems"], sentences=sentences, materials=state["materials"],
                )
            except Exception as exc:
                LOG.warning("appeal reevaluation failed: %s", type(exc).__name__)
                if not allow_fallback:
                    raise hitl.ReviewUnavailable("reevaluation_failed") from None
        if items is None:
            items = [item.model_copy(update={"rationale": FALLBACK_NOTE + item.rationale}) for item in rule_items]

        with hitl.database() as db:
            db.execute(
                """
                UPDATE appeals SET ai_review_items = %s, ai_suggested_score = %s, status = 'pending_instructor'
                WHERE appeal_id = %s AND status = 'ai_reviewing'
                """,
                (Jsonb([item.model_dump(exclude_none=True) for item in items]), total, appeal_id),
            )
        return {"reviewed": True}

    def await_instructor(state: AppealState) -> dict:
        # 재개하면 이 노드가 처음부터 다시 실행되므로 interrupt 앞에는 부수 효과를 두지 않는다
        decision = interrupt({"appealId": state["appeal_id"]})
        return {"action": decision["action"]}

    def apply_correction(state: AppealState) -> dict:
        with hitl.database() as db:
            row = db.execute(
                "SELECT decided_by FROM appeals WHERE appeal_id = %s", (state["appeal_id"],),
            ).fetchone()
        if row is None or row["decided_by"] is None:
            raise ResumeDataError("invalid_recorded_decision")
        try:
            runtime.call_tool(row["decided_by"], "grade_apply_appeal_correction", {"appeal_id": state["appeal_id"]})
        except mcp_client.McpToolError as exc:
            _, marker, code = str(exc).partition("INVALID_DECISION: ")
            if marker:
                raise ResumeDataError(code.strip()) from None
            raise hitl.ReviewUnavailable("correction_tool_failed") from None
        return {}

    def keep_score(state: AppealState) -> dict:
        with hitl.database() as db:
            resume_appeal(db, job)
        return {}

    def route_decision(state: AppealState) -> str:
        if state["action"] == "correct":
            return "apply_correction"
        if state["action"] == "maintain":
            return "keep_score"
        raise ResumeDataError("invalid_decision_action")

    graph = StateGraph(AppealState)
    graph.add_node("load_appeal", load_appeal)
    graph.add_node("retrieve_material", retrieve_material)
    graph.add_node("reevaluate", evaluate)
    graph.add_node("await_instructor", await_instructor)
    graph.add_node("apply_correction", apply_correction)
    graph.add_node("keep_score", keep_score)
    graph.add_edge(START, "load_appeal")
    graph.add_conditional_edges(
        "load_appeal", lambda s: "await_instructor" if s["reviewed"] else "retrieve_material",
        ["await_instructor", "retrieve_material"],
    )
    graph.add_edge("retrieve_material", "reevaluate")
    graph.add_edge("reevaluate", "await_instructor")
    graph.add_conditional_edges("await_instructor", route_decision, ["apply_correction", "keep_score"])
    graph.add_edge("apply_correction", END)
    graph.add_edge("keep_score", END)
    return graph.compile(checkpointer=checkpointer)


def run_appeal_job(job: dict, *, runtime: AppealRuntime, allow_fallback: bool) -> None:
    with hitl.checkpoint_saver() as saver:
        graph = build_appeal_graph(runtime, saver, job=job, allow_fallback=allow_fallback)
        hitl.advance(
            graph, job, {"appeal_id": job["subject_id"], "thread_id": job["thread_id"]},
            resume_job_type="resume_appeal", actions=("correct", "maintain"),
        )
