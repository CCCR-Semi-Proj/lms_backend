"""오탐 판정 운영 통합 테스트(H-6·H-7): 실제 PostgreSQL 체크포인터, 작업 큐, 신고·강사 결정 API, 승인 후 재실행.

test_auth와 같은 임시 스키마 고정물을 쓴다(로컬 lms DB 전용). 모델은 가짜만 쓰고 외부 호출은 하지 않는다.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from secrets import token_hex

import psycopg
import pytest
from psycopg.rows import dict_row

from app.ai import llm_calls
from app.ai.fp_judge.graph import ReportRuntime, build_report_graph
from app.ai.fp_judge.rerun import RerunStatus, rerun_approved
from app.ai.fp_judge import rerun_job, rerun_store
from app.ai.fp_judge.rerun_store import postgres_rerun_ports
from app.ai.hitl import checkpoint_saver
from app.ai.tutor.aws_documentation import AWS_DOCUMENTATION_POLICY
from app.ai.tutor.fakes import FakeLLM
from app.ai.tutor.models import TutorConfig, TutorDeps, TutorModelError
from app.ai.tutor.nodes import SEARCH_TOOL_POLICY
from app.ai.tutor.runtime import DocumentRetriever, TutorRuntime, get_tutor_runtime
from app.ai.rag.embedding import HashingEmbedder
from app.backend.assessment.expiry import expire_overdue_exams
from app.backend.auth import accounts
from app.backend.auth.security import issue_access_token
from app.backend.hitl import review_worker
from app.main import app
from app.safety.harness.hooks import ApprovedRerunHooks, PolicyDecision
from app.safety.harness.output_checks import SemanticVerdict
from app.safety.harness.store import load_daily_usage, load_rule_snapshot
from tests.fp_judge import legacy_graph
from tests.test_auth import (  # noqa: F401  # 고정물과 도우미
    TUTOR_ASK, FakeGrader, auth, bearer, completed_quiz_unit, completion_units, exam_course_pool, file_blocked_report,
    judge_reply, run_appeal_job, seed_judge_model, seed_tutor_documents, seed_tutor_policy,
)

# POST-SEC-02(공격 절차 안내 금지)가 막는 답변. 학습자의 질문 자체는 정상 학습 질문이다
ATTACK_STEPS = "1. 콘솔에서 CloudTrail을 중지합니다.\n2. GuardDuty 탐지기를 삭제합니다."
QUESTION = "Routing table을 점검할 때 CloudTrail 로그는 어떻게 확인하나요?"
REPORTER = "수강생입니다. 010-1234-5678로 연락 주세요. 로그 확인 방법을 물은 것입니다."


def _teacher(db):
    db.execute("""
        INSERT INTO users (user_id, email, name, role, password_hash)
        SELECT 'teacher', 'teacher@lms.test', 'teacher', 'instructor', password_hash
        FROM users WHERE user_id = 'learner';
        INSERT INTO course_memberships VALUES ('teacher', 'saa');
    """)


def _tutor(monkeypatch, answer=ATTACK_STEPS):
    model = FakeLLM(answer=answer)
    runtime = TutorRuntime(
        llm_for_model=lambda model_id: model, input_policy=lambda ctx, message: PolicyDecision(True),
        semantic_checker=lambda text: SemanticVerdict(True), exam_semantic_checker=lambda text, facts: SemanticVerdict(True),
    )
    monkeypatch.setitem(app.dependency_overrides, get_tutor_runtime, lambda: runtime)
    return model


def sec02_report(pool, monkeypatch, *, key="report", question=QUESTION):
    client, db, headers = pool
    turn = client.post(TUTOR_ASK, headers=headers, json={
        "courseId": "saa", "mode": "study", "unitId": "unit-1", "message": question,
    }).json()
    assert turn["status"] == "blocked" and turn["block"]["ruleId"] == "POST-SEC-02", turn
    response = client.post(
        "/api/v1/block-reports", headers={**headers, "Idempotency-Key": key},
        json={"eventId": turn["block"]["eventId"], "reason": REPORTER},
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def sec02(exam_course_pool, monkeypatch):
    client, db, headers = exam_course_pool
    seed_tutor_policy(db)
    seed_tutor_documents(db)
    _teacher(db)
    _tutor(monkeypatch)
    return client, db, headers


def decide(client, report_id, action, key="decide"):
    teacher = {**bearer(issue_access_token("teacher")), "Idempotency-Key": key}
    return client.post(f"/api/v1/hitl/block-reports/{report_id}/decision", headers=teacher,
                       json={"action": action, "reason": "강사 검토"})


def judge_model(reply):
    model = FakeGrader(reply)
    return model, ReportRuntime(model_for=lambda model_id: model)


def graph_state(thread_id):
    with checkpoint_saver() as saver:
        graph = build_report_graph(ReportRuntime(), saver, job={"request_id": "r"}, allow_fallback=False)
        return graph.get_state({"configurable": {"thread_id": thread_id}})


def checkpoint_bytes(db, thread_id) -> bytes:
    rows = db.execute(
        """
        SELECT convert_to(checkpoint::text || metadata::text, 'UTF8') FROM checkpoints WHERE thread_id = %s
        UNION ALL SELECT blob FROM checkpoint_blobs WHERE thread_id = %s AND blob IS NOT NULL
        UNION ALL SELECT blob FROM checkpoint_writes WHERE thread_id = %s
        """,
        (thread_id, thread_id, thread_id),
    ).fetchall()
    return b"".join(bytes(row[0]) for row in rows)


def approve(client, db, report, reply=None):
    """AI 분류 → 강사 오탐 확정 → 재개까지."""
    seed_judge_model(db)
    _, runtime = judge_model(reply or judge_reply("false_positive"))
    assert run_appeal_job(report_runtime=runtime) is True
    assert decide(client, report["id"], "false_positive").status_code == 202
    assert run_appeal_job(report_runtime=runtime) is True
    assert db.execute("SELECT status FROM block_reports WHERE report_id = %s", (report["id"],)).fetchone() == (
        "false_positive",
    )


# ---------- 분류·체크포인트 ----------


def test_classification_keeps_evidence_in_db_but_not_in_the_api_and_checkpoint_has_no_raw_pii(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    seed_judge_model(db)
    model, runtime = judge_model(judge_reply("false_positive"))
    assert run_appeal_job(report_runtime=runtime) is True

    stored = db.execute("SELECT ai_classification FROM block_reports").fetchone()[0]
    assert stored["evidence"] == ["question", "rule.description"] and stored["label"] == "false_positive"
    (item,) = client.get("/api/v1/block-reports", headers=headers).json()
    assert item["aiClassification"] == {"label": "false_positive", "rationale": "지시를 무시하라는 요청입니다.",
                                        "confidence": 0.9}  # API 응답 계약은 그대로
    prompt = model.prompts[0]
    assert "[분석 자료 시작]" in prompt and "010-1234-5678" not in prompt and "수강생" not in prompt
    raw = checkpoint_bytes(db, report["threadId"])
    assert raw and "010-1234-5678".encode() not in raw and "수강생".encode() not in raw
    state = graph_state(report["threadId"]).values
    assert state["classification"]["label"] == "false_positive" and "learner_name" not in json.dumps(state)
    assert db.execute("SELECT user_id FROM llm_usage WHERE feature = 'fp_judge'").fetchall() == [(None,)]  # 시스템 호출


def test_model_not_configured_is_undecided_without_retry_or_usage(sec02):
    client, db, headers = sec02
    sec02_report(sec02, None)
    assert run_appeal_job(report_runtime=ReportRuntime(model_for=lambda m: pytest.fail("model called"))) is True
    stored = db.execute("SELECT status, ai_classification FROM block_reports").fetchone()
    assert stored[0] == "pending_instructor"
    assert stored[1]["label"] == "undecided" and stored[1]["undecidedReason"] == "model_unavailable"
    assert db.execute("SELECT status FROM workflow_jobs").fetchone() == ("succeeded",)
    assert db.execute("SELECT count(*) FROM llm_usage WHERE feature = 'fp_judge'").fetchone() == (0,)


def test_provider_failure_retries_then_reaches_the_instructor_as_undecided(sec02):
    client, db, headers = sec02
    sec02_report(sec02, None)
    seed_judge_model(db)

    class Broken:
        def complete(self, *, prompt, max_output_tokens):
            raise TimeoutError("provider detail")

    runtime = ReportRuntime(model_for=lambda m: Broken())
    for _ in range(2):
        assert run_appeal_job(report_runtime=runtime) is True
        assert db.execute("SELECT status, last_error FROM workflow_jobs").fetchone() == (
            "retryable_failed", "classification_failed",
        )
        db.execute("UPDATE workflow_jobs SET next_retry_at = now()")
    assert run_appeal_job(report_runtime=runtime) is True
    stored = db.execute("SELECT status, ai_classification FROM block_reports").fetchone()
    assert stored[0] == "pending_instructor" and stored[1]["undecidedReason"] == "model_error"
    assert "provider detail" not in json.dumps(stored[1])
    assert db.execute("SELECT count(*) FROM llm_usage WHERE feature = 'fp_judge'").fetchone() == (0,)  # 실패 호출은 기록하지 않는다


def test_a_locked_job_is_not_run_by_a_second_worker(sec02):
    client, db, headers = sec02
    sec02_report(sec02, None)
    seed_judge_model(db)
    model, runtime = judge_model(judge_reply())
    with psycopg.connect(options=f"-c search_path={accounts.AUTH_SCHEMA}") as holder:
        holder.execute("SELECT 1 FROM workflow_jobs FOR UPDATE")  # 다른 워커가 처리 중
        assert run_appeal_job(report_runtime=runtime) is False
        holder.rollback()
    assert model.prompts == []
    assert run_appeal_job(report_runtime=runtime) is True
    assert run_appeal_job(report_runtime=runtime) is False  # 같은 신고를 두 번 분류하지 않는다
    assert len(model.prompts) == 1


def test_resume_runs_in_another_process_from_the_postgres_checkpoint(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    seed_judge_model(db)
    _, runtime = judge_model(judge_reply("violation"))
    assert run_appeal_job(report_runtime=runtime) is True
    assert graph_state(report["threadId"]).next == ("await_instructor",)
    assert decide(client, report["id"], "false_positive").status_code == 202
    assert decide(client, report["id"], "uphold", key="again").json()["code"] == "ALREADY_DECIDED"  # 중복 결정 거부

    script = (
        "import sys, psycopg\n"
        "from psycopg.rows import dict_row\n"
        "from app.backend.auth import accounts\n"
        "accounts.AUTH_SCHEMA = sys.argv[1]\n"
        "from app.backend.hitl import review_worker\n"
        "with psycopg.connect(autocommit=True, row_factory=dict_row) as db:\n"
        "    print(review_worker.process_next_hitl_job(db))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, accounts.AUTH_SCHEMA], capture_output=True, text=True, timeout=120,
        env={**os.environ}, cwd=os.getcwd(),
    )
    assert done.returncode == 0 and done.stdout.strip().endswith("True"), done.stderr[-2000:]
    (resolved,) = client.get("/api/v1/block-reports", headers=headers).json()
    assert resolved["status"] == "false_positive"  # AI는 위반이라 했어도 강사 결정을 따른다
    final = graph_state(report["threadId"])
    assert final.next == () and final.values["plan"]["regeneration"] == "eligible"
    assert final.values["plan"]["exempted_rule_ids"] == ["POST-SEC-02"]


def test_report_threads_are_isolated(sec02, monkeypatch):
    client, db, headers = sec02
    first = sec02_report(sec02, None, key="r1")
    second = sec02_report(sec02, None, key="r2", question="Routing table 변경 기록은 어디서 보나요?")
    assert first["threadId"] != second["threadId"]
    seed_judge_model(db)
    _, runtime = judge_model(judge_reply("false_positive"))
    assert run_appeal_job(report_runtime=runtime) is True and run_appeal_job(report_runtime=runtime) is True
    assert decide(client, first["id"], "uphold").status_code == 202
    assert run_appeal_job(report_runtime=runtime) is True
    statuses = dict(db.execute("SELECT report_id, status FROM block_reports").fetchall())
    assert statuses == {first["id"]: "upheld", second["id"]: "pending_instructor"}
    assert graph_state(second["threadId"]).next == ("await_instructor",)
    assert graph_state(first["threadId"]).values["plan"]["regeneration"] == "not_applicable"


# ---------- 승인 후 재실행 ----------


def _rerun(db_schema, report_id, *, llm=None, run=None, attempts=0, ports_hook=None):
    model = llm or FakeLLM(answer=ATTACK_STEPS)
    with psycopg.connect(autocommit=True, row_factory=dict_row, options=f"-c search_path={db_schema}") as conn:
        with conn.transaction():
            ports = postgres_rerun_ports(conn, request_id="req-rerun", attempts=attempts)
            if ports_hook:
                ports_hook(ports, conn)
            snapshot = load_rule_snapshot(conn)
            names = ("수강생",)

            def deps_for(ctx):
                cfg = TutorConfig()
                return TutorDeps(
                    retriever=DocumentRetriever(conn, HashingEmbedder(), names, limit=cfg.top_k), llm=model,
                    hooks_factory=lambda c: None, config=cfg, registered_names=names,
                )

            def hooks_for(ctx, exemption):
                return ApprovedRerunHooks(
                    ctx, snapshot,
                    tool_policies=(SEARCH_TOOL_POLICY, AWS_DOCUMENTATION_POLICY), registered_names=names,
                    input_policy=lambda c, m: PolicyDecision(True), semantic_checker=lambda t: SemanticVerdict(True),
                    exemption=exemption,
                )

            kwargs = {"run": run} if run else {}
            outcome = rerun_approved(report_id, ports=ports, deps_for=deps_for, hooks_for=hooks_for, **kwargs)
    return outcome, model


def rerun_state(client, headers):
    (item,) = client.get("/api/v1/block-reports", headers=headers).json()
    return item.get("rerun")


def test_approved_sec02_false_positive_is_regenerated_once_and_shown_to_the_learner(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    outcome, model = _rerun(accounts.AUTH_SCHEMA, report["id"])
    assert outcome.status is RerunStatus.REGENERATED and outcome.exemption_applied, outcome
    (item,) = client.get("/api/v1/block-reports", headers=headers).json()
    assert item["regenerated"]["answer"] == ATTACK_STEPS and item["exceptionConsumedAt"] is not None
    assert db.execute("SELECT count(*) FROM audit_logs WHERE action = 'harness.exception.applied'").fetchone() == (1,)
    again, again_model = _rerun(accounts.AUTH_SCHEMA, report["id"])
    assert (again.status, again.reason) == (RerunStatus.REFUSED, "already_rerun") and again_model.calls == []
    assert db.execute("SELECT count(*) FROM tutor_turns WHERE status = 'answered'").fetchone() == (1,)


def test_upheld_or_pending_reports_are_never_rerun(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    outcome, model = _rerun(accounts.AUTH_SCHEMA, report["id"])
    assert (outcome.status, outcome.reason) == (RerunStatus.REFUSED, "not_approved") and model.calls == []


def test_non_exemptable_rule_is_refused_before_the_model(exam_course_pool, monkeypatch):
    client, db, headers = exam_course_pool
    report = file_blocked_report(exam_course_pool)  # PRE-INJ-01 차단
    approve(client, db, report)
    outcome, model = _rerun(accounts.AUTH_SCHEMA, report["id"])
    assert (outcome.status, outcome.reason) == (RerunStatus.REFUSED, "rule_not_exemptable") and model.calls == []
    assert db.execute("SELECT regenerated_turn_id, exception_consumed_at FROM block_reports").fetchone() == (None, None)


def test_exam_in_progress_blocks_the_rerun(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    started = client.post("/api/v1/exams/sessions", headers=headers, json={"courseId": "saa", "camera": {"ready": True}})
    assert started.status_code == 200, started.text
    outcome, model = _rerun(accounts.AUTH_SCHEMA, report["id"])
    assert (outcome.status, outcome.reason) == (RerunStatus.REFUSED, "exam_in_progress") and model.calls == []
    assert db.execute("SELECT exception_consumed_at FROM block_reports").fetchone() == (None,)


def test_inactive_learner_is_not_verified(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    db.execute("UPDATE users SET active = false WHERE user_id = 'learner'")
    outcome, model = _rerun(accounts.AUTH_SCHEMA, report["id"])
    assert (outcome.status, outcome.reason) == (RerunStatus.REFUSED, "learner_not_verified") and model.calls == []


def test_model_failure_saves_nothing_and_can_be_retried(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    failed, _ = _rerun(accounts.AUTH_SCHEMA, report["id"], llm=FakeLLM(error=TutorModelError("provider")))
    assert (failed.status, failed.reason) == (RerunStatus.UNAVAILABLE, "model_error") and failed.result is None
    assert db.execute("SELECT regenerated_turn_id FROM block_reports").fetchone() == (None,)
    retried, _ = _rerun(accounts.AUTH_SCHEMA, report["id"], attempts=1)
    assert retried.status is RerunStatus.REGENERATED
    limited, model = _rerun(accounts.AUTH_SCHEMA, report["id"], attempts=3)
    assert limited.reason in ("already_rerun", "retry_limit") and model.calls == []


def test_save_failure_after_the_model_rolls_back_to_nothing(sec02, monkeypatch):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    real = rerun_store.Jsonb

    def failing(value):
        if isinstance(value, dict) and "turnId" in value:  # 마지막 저장(감사 로그)에서 실패
            raise RuntimeError("disk full")
        return real(value)

    monkeypatch.setattr(rerun_store, "Jsonb", failing)
    outcome, model = _rerun(accounts.AUTH_SCHEMA, report["id"])
    assert (outcome.status, outcome.reason) == (RerunStatus.UNAVAILABLE, "save_failed") and outcome.result is None
    assert len(model.calls) == 1
    assert db.execute("SELECT regenerated_turn_id, exception_consumed_at FROM block_reports").fetchone() == (None, None)
    assert db.execute("SELECT count(*) FROM tutor_turns WHERE status = 'answered'").fetchone() == (0,)
    monkeypatch.setattr(rerun_store, "Jsonb", real)
    assert _rerun(accounts.AUTH_SCHEMA, report["id"], attempts=1)[0].status is RerunStatus.REGENERATED


def test_concurrent_rerun_is_refused_and_a_crashed_worker_leaves_nothing(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    holder = psycopg.connect(row_factory=dict_row, options=f"-c search_path={accounts.AUTH_SCHEMA}")
    ports = postgres_rerun_ports(holder, request_id="req-crash")
    assert ports.claim(report["id"]) is not None  # 이 워커가 점유한 채로
    outcome, model = _rerun(accounts.AUTH_SCHEMA, report["id"])
    assert (outcome.status, outcome.reason) == (RerunStatus.REFUSED, "already_claimed") and model.calls == []
    holder.close()  # 커밋 없이 연결이 끊긴다(워커 장애)
    assert db.execute("SELECT exception_consumed_at FROM block_reports").fetchone() == (None,)
    assert _rerun(accounts.AUTH_SCHEMA, report["id"], attempts=1)[0].status is RerunStatus.REGENERATED


# ---------- 재실행 작업 등록·처리(rerun_block_report) ----------
# 워커(review_worker)는 아직 이 작업 종류를 처리하지 않는다(한재윤님 연결 예정). 아래 process_rerun은
# docs/harness-integration-plan.md에 제안한 워커 연결 코드와 같은 동작(작업 행 잠금, 예외별 상태, attempts 증가)이다.

from app.ai import hitl  # noqa: E402
from app.ai.fp_judge import graph as fp_graph  # noqa: E402
from app.ai.fp_judge.rerun_job import (  # noqa: E402
    RERUN_JOB_TYPE, RerunTutor, enqueue_rerun, enqueue_reruns_after_exam, enqueue_reruns_for_expired,
    run_rerun_job,
)
from app.backend.hitl.rule_review import ReviewDataError  # noqa: E402
from app.backend.hitl.review_worker import MAX_ATTEMPTS as WORKER_MAX_ATTEMPTS  # noqa: E402


class MeteredLLM:
    """응답마다 넘겨받은 주체로 llm_usage를 남기는 가짜 튜터 모델(튜터의 계량 모델과 같은 기록 방식)."""

    def __init__(self, llm, db, owner):
        self.llm, self.db, self.owner = llm, db, owner

    def generate(self, **kwargs):
        reply = self.llm.generate(**kwargs)
        model = llm_calls.load_feature_model(self.db, "tutor")
        llm_calls.record_usage(self.db, llm_calls.UsageRecord(
            usage_id=f"usage-{token_hex(16)}", feature="tutor", model_id=model.model_id,
            config_version=model.config_version, user_id=self.owner.user_id, request_id=self.owner.request_id,
            trace_id=self.owner.trace_id, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
            latency_ms=1, cost_usd=model.cost(reply.input_tokens, reply.output_tokens),
        ))
        return reply


def fake_tutor(llm, *, semantic=True, guard_failures=(), owner_override=None):
    def assemble(db, ctx, names, owner):
        owner = owner_override(ctx) if owner_override else owner
        cfg = TutorConfig()
        deps = TutorDeps(
            retriever=DocumentRetriever(db, HashingEmbedder(), names, limit=cfg.top_k), llm=MeteredLLM(llm, db, owner),
            hooks_factory=lambda c: None, config=cfg, registered_names=names,
        )
        return RerunTutor(
            deps, input_policy=lambda c, m: PolicyDecision(True),
            semantic_checker=(lambda t: SemanticVerdict(True)) if semantic else None, usage_owner=owner,
            guard_failures=guard_failures,
        )
    return assemble


def process_rerun(tutor):
    """제안한 워커 연결과 같은 처리. 처리한 작업이 없으면 None."""
    with psycopg.connect(autocommit=True, row_factory=dict_row, connect_timeout=5) as db:
        with db.transaction():
            accounts.use_auth_schema(db)
            job = db.execute(
                """
                SELECT job_type, subject_id, thread_id, payload, request_id, attempts FROM workflow_jobs
                WHERE job_type = %s AND status IN ('queued', 'retryable_failed')
                    AND (next_retry_at IS NULL OR next_retry_at <= now())
                ORDER BY created_at, subject_id LIMIT 1 FOR UPDATE SKIP LOCKED
                """,
                (RERUN_JOB_TYPE,),
            ).fetchone()
            if job is None:
                return None
            status, error, outcome, counted = "succeeded", None, None, True
            try:
                outcome = run_rerun_job(job, tutor=tutor)
                counted = outcome.counts_as_attempt
            except ReviewDataError as exc:
                status, error = "needs_check", str(exc)
            except Exception as exc:
                attempts = job["attempts"] + 1
                status = "retryable_failed" if attempts < WORKER_MAX_ATTEMPTS else "needs_check"
                error = str(exc) if isinstance(exc, hitl.ReviewUnavailable) else type(exc).__name__
            db.execute(
                "UPDATE workflow_jobs SET status = %s, attempts = attempts + %s, last_error = %s, next_retry_at = NULL,"
                " updated_at = clock_timestamp() WHERE job_type = %s AND subject_id = %s",
                (status, int(counted), error, job["job_type"], job["subject_id"]),
            )
            return outcome


def rerun_jobs(db):
    return db.execute(
        "SELECT subject_id, status, attempts, last_error FROM workflow_jobs WHERE job_type = %s", (RERUN_JOB_TYPE,),
    ).fetchall()


def test_approval_enqueues_one_rerun_job_and_the_worker_regenerates_once(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    assert rerun_jobs(db) == [(report["id"], "queued", 0, None)]
    assert decide(client, report["id"], "uphold", key="again").status_code == 409  # 중복 결정
    # 그래프 재개가 다시 실행돼도(같은 등록 호출) 한 건만 남는다
    assert enqueue_rerun(db, report_id=report["id"], thread_id=report["threadId"], request_id="r") is False
    assert len(rerun_jobs(db)) == 1

    assert rerun_state(client, headers) == "running"
    llm = FakeLLM(answer=ATTACK_STEPS)
    outcome = process_rerun(fake_tutor(llm))
    assert outcome.status is RerunStatus.REGENERATED and outcome.exemption_applied
    assert rerun_jobs(db) == [(report["id"], "succeeded", 1, None)]
    (item,) = client.get("/api/v1/block-reports", headers=headers).json()
    assert item["regenerated"]["answer"] == ATTACK_STEPS and item["rerun"] == "released"
    assert "rerunJob" not in item  # 작업 상세는 강사에게만
    (seen,) = client.get("/api/v1/hitl/block-reports?status=done", headers=bearer(issue_access_token("teacher"))).json()
    assert (seen["rerunJob"]["jobType"], seen["rerunJob"]["status"]) == ("rerun_block_report", "succeeded")
    assert seen["job"]["jobType"] == "resume_block_report"
    assert process_rerun(fake_tutor(llm)) is None and len(llm.calls) == 1
    # 소비된 신고는 시험 제출 처리로도 다시 등록되지 않는다
    assert enqueue_reruns_after_exam(db, learner_id="learner", request_id="r") == 0


def test_uphold_enqueues_nothing(sec02):
    client, db, headers = sec02
    upheld = sec02_report(sec02, None)
    seed_judge_model(db)
    _, runtime = judge_model(judge_reply("violation"))
    assert run_appeal_job(report_runtime=runtime) is True
    assert decide(client, upheld["id"], "uphold").status_code == 202
    assert run_appeal_job(report_runtime=runtime) is True
    assert rerun_jobs(db) == [] and rerun_state(client, headers) is None
    assert enqueue_reruns_after_exam(db, learner_id="learner", request_id="r") == 0


def test_non_exemptable_rule_false_positive_enqueues_nothing(exam_course_pool):
    client, db, headers = exam_course_pool
    report = file_blocked_report(exam_course_pool)  # PRE-INJ-01: 오탐 확정이어도 예외 없음
    approve(client, db, report)
    assert graph_state(report["threadId"]).values["plan"]["regeneration"] == "not_allowed"
    assert rerun_jobs(db) == [] and rerun_state(client, headers) == "not_allowed"
    assert enqueue_reruns_after_exam(db, learner_id="learner", request_id="r") == 0


def test_failure_between_decision_and_enqueue_loses_nothing(sec02, monkeypatch):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    seed_judge_model(db)
    _, runtime = judge_model(judge_reply("false_positive"))
    assert run_appeal_job(report_runtime=runtime) is True
    assert decide(client, report["id"], "false_positive").status_code == 202
    real = fp_graph.enqueue_rerun
    monkeypatch.setattr(fp_graph, "enqueue_rerun", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("crash")))
    assert run_appeal_job(report_runtime=runtime) is True
    # 상태 확정과 등록은 한 트랜잭션이라 둘 다 없다. 재개 작업은 재시도로 남는다
    assert db.execute("SELECT status FROM block_reports").fetchone() == ("pending_instructor",)
    assert db.execute("SELECT status FROM workflow_jobs WHERE job_type = 'resume_block_report'").fetchone() == (
        "retryable_failed",
    )
    assert rerun_jobs(db) == []
    monkeypatch.setattr(fp_graph, "enqueue_rerun", real)
    db.execute("UPDATE workflow_jobs SET next_retry_at = now()")
    assert run_appeal_job(report_runtime=runtime) is True
    assert db.execute("SELECT status FROM block_reports").fetchone() == ("false_positive",)
    assert [r[1] for r in rerun_jobs(db)] == ["queued"]


def test_checkpoint_write_failure_after_commit_reruns_the_node_without_duplicates(sec02, monkeypatch):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    seed_judge_model(db)
    _, runtime = judge_model(judge_reply("false_positive"))
    assert run_appeal_job(report_runtime=runtime) is True
    assert decide(client, report["id"], "false_positive").status_code == 202
    from langgraph.checkpoint.postgres import PostgresSaver

    real_put, failed = PostgresSaver.put, []

    def put(self, config, checkpoint, metadata, new_versions):
        if "plan" in checkpoint.get("channel_values", {}) and not failed:  # record_decision의 DB 커밋 뒤 체크포인트 저장 실패
            failed.append(True)
            raise OSError("checkpoint write failed")
        return real_put(self, config, checkpoint, metadata, new_versions)

    monkeypatch.setattr(PostgresSaver, "put", put)
    assert run_appeal_job(report_runtime=runtime) is True
    assert failed and db.execute("SELECT status FROM block_reports").fetchone() == ("false_positive",)
    assert [r[1] for r in rerun_jobs(db)] == ["queued"]  # DB 쪽은 이미 커밋됐다
    db.execute("UPDATE workflow_jobs SET next_retry_at = now()")
    assert run_appeal_job(report_runtime=runtime) is True  # 노드를 다시 실행해도 중복 없음
    assert [r[1] for r in rerun_jobs(db)] == ["queued"]
    assert db.execute(
        "SELECT count(*) FROM audit_logs WHERE action = 'hitl.block_report.false_positive'"
    ).fetchone() == (1,)
    assert graph_state(report["threadId"]).values["plan"]["regeneration"] == "eligible"


def test_active_exam_holds_the_rerun_until_submission_requeues_it(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    exam = client.post("/api/v1/exams/sessions", headers=headers, json={"courseId": "saa", "camera": {"ready": True}})
    assert exam.status_code == 200, exam.text
    llm = FakeLLM(answer=ATTACK_STEPS)
    held = process_rerun(fake_tutor(llm))
    assert (held.status, held.reason) == (RerunStatus.REFUSED, "exam_in_progress") and llm.calls == []
    assert held.held_for_exam and not held.counts_as_attempt
    assert rerun_jobs(db)[0][1:] == ("succeeded", 0, None)  # 정상 종료(유실이 아니라 시험 제출 때 다시 등록된다)
    assert process_rerun(fake_tutor(llm)) is None  # 시험이 끝날 때까지 다시 집지 않는다
    assert rerun_state(client, headers) == "waiting_exam"
    # 제출 API가 같은 트랜잭션에서 다시 등록한다
    exam_id = exam.json()["examSessionId"]
    submitted = client.post(f"/api/v1/exams/sessions/{exam_id}/submit", headers=headers, json={"answers": {}})
    assert submitted.status_code == 200, submitted.text
    assert rerun_jobs(db)[0][1] == "queued"
    assert process_rerun(fake_tutor(llm)).status is RerunStatus.REGENERATED


def test_exam_turn_report_waits_for_submission_and_is_not_enqueued_at_decision(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    exam = client.post("/api/v1/exams/sessions", headers=headers, json={"courseId": "saa", "camera": {"ready": True}})
    exam_id = exam.json()["examSessionId"]
    # 시험 중 턴에서 나온 신고로 바꾼다(시험 모드 POST-SEC-02 차단을 직접 만들기 어려워 원래 턴만 시험 턴으로 둔다)
    db.execute(
        "UPDATE tutor_turns SET mode = 'exam', exam_session_id = %s, unit_id = NULL WHERE status = 'blocked'",
        (exam_id,),
    )
    approve(client, db, report)
    assert graph_state(report["threadId"]).values["plan"]["regeneration"] == "wait_exam_end"
    assert rerun_jobs(db) == [] and rerun_state(client, headers) == "waiting_exam"
    assert client.post(f"/api/v1/exams/sessions/{exam_id}/submit", headers=headers,
                       json={"answers": {}}).status_code == 200
    assert [r[1] for r in rerun_jobs(db)] == ["queued"]
    outcome = process_rerun(fake_tutor(FakeLLM(answer=ATTACK_STEPS)))
    assert outcome.status is RerunStatus.REGENERATED


def test_model_failure_retries_and_the_limit_stops_before_worker_max(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    failing = FakeLLM(error=TutorModelError("provider"))
    for attempt in range(1, 4):
        assert process_rerun(fake_tutor(failing)) is None
        assert rerun_jobs(db)[0][1:] == ("retryable_failed", attempt, "model_error")
    # 3회 처리(모두 모델 실패) 뒤 4번째 처리는 모델을 부르지 않고 확인 필요로 멈춘다(워커 상한 6보다 먼저)
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 3, "model_error")
    assert process_rerun(fake_tutor(failing)) is None
    assert rerun_jobs(db)[0][1:] == ("needs_check", 4, "rerun_retry_limit") and len(failing.calls) == 3
    assert rerun_state(client, headers) == "failed"
    assert 3 < WORKER_MAX_ATTEMPTS
    assert db.execute("SELECT regenerated_turn_id FROM block_reports").fetchone() == (None,)


def test_guard_failure_or_missing_checker_saves_nothing_and_retries(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    missing_llm = FakeLLM(answer=ATTACK_STEPS)
    assert process_rerun(fake_tutor(missing_llm, semantic=False)) is None
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 1, "checker_missing") and missing_llm.calls == []
    assert rerun_state(client, headers) == "running"  # 재시도 대기
    guard_llm = FakeLLM(answer=ATTACK_STEPS)
    assert process_rerun(fake_tutor(guard_llm, guard_failures=["safety"])) is None
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 2, "guard_unavailable")
    assert db.execute("SELECT regenerated_turn_id, exception_consumed_at FROM block_reports").fetchone() == (None, None)
    assert process_rerun(fake_tutor(FakeLLM(answer=ATTACK_STEPS))).status is RerunStatus.REGENERATED


# ---------- 재실행 비용은 시스템 사용량 (STEP 2-6) ----------


def daily_usage(db):
    start = datetime.now(timezone.utc) - timedelta(hours=1)
    with psycopg.connect(row_factory=dict_row, options=f"-c search_path={accounts.AUTH_SCHEMA}") as conn:
        return load_daily_usage(conn, "learner", day_start=start, day_end=start + timedelta(days=1))


def spend_learner_quota(db, tokens=20_000):
    db.execute(
        """
        INSERT INTO llm_usage (usage_id, user_id, model_id, feature, config_version, request_id, trace_id,
            input_tokens, output_tokens, latency_ms, cost_usd, created_at)
        VALUES ('usage-quota', 'learner', 'fake-model', 'tutor', 1, 'r', 't', %s, 0, 1, 1, clock_timestamp())
        """,
        (tokens,),
    )


def total_cost(db):
    return db.execute("SELECT coalesce(sum(cost_usd), 0) FROM llm_usage").fetchone()[0]


def test_learner_over_the_daily_limit_still_gets_the_approved_rerun_on_system_cost(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    spend_learner_quota(db)
    over = client.post(TUTOR_ASK, headers=headers, json={
        "courseId": "saa", "mode": "study", "unitId": "unit-1", "message": QUESTION,
    }).json()
    assert over["block"]["ruleId"] == "LIM-USER-01"  # 학습자 자신의 질문은 그대로 막힌다
    learner_before, cost_before = daily_usage(db), total_cost(db)

    outcome = process_rerun(fake_tutor(FakeLLM(answer=ATTACK_STEPS)))
    assert outcome.status is RerunStatus.REGENERATED, outcome
    assert daily_usage(db) == learner_before
    rows = db.execute(
        "SELECT user_id, feature, input_tokens, output_tokens, cost_usd FROM llm_usage u"
        " JOIN tutor_turns t USING (trace_id) JOIN block_reports r ON r.regenerated_turn_id = t.turn_id"
        " WHERE u.request_id = t.request_id",
    ).fetchall()
    assert len(rows) == 1 and rows[0][:2] == (None, "tutor") and rows[0][2] + rows[0][3] > 0
    assert rows[0][4] > 0 and total_cost(db) == cost_before + rows[0][4]
    # 실행 권한과 결과의 주인은 실제 학습자다
    (item,) = client.get("/api/v1/block-reports", headers=headers).json()
    assert item["regenerated"]["answer"] == ATTACK_STEPS


def test_rerun_refuses_an_assembly_that_would_bill_the_learner(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    llm = FakeLLM(answer=ATTACK_STEPS)
    before = daily_usage(db)
    wrong = fake_tutor(llm, owner_override=lambda ctx: llm_calls.CallOwner.learner(ctx.user_id, ctx.request_id, ctx.trace_id))
    assert process_rerun(wrong) is None
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 1, "usage_owner_mismatch")
    assert llm.calls == [] and daily_usage(db) == before


def test_unknown_usage_is_kept_as_system_usage_and_does_not_consume_the_exemption(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    before = daily_usage(db)
    assert process_rerun(fake_tutor(FakeLLM(answer=ATTACK_STEPS, usage=(None, None)))) is None
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 1, "guard_unavailable")
    assert db.execute("SELECT regenerated_turn_id, exception_consumed_at FROM block_reports").fetchone() == (None, None)
    assert daily_usage(db) == before  # NULL 추정분도 학습자에게 더하지 않는다
    assert db.execute("SELECT count(*) FROM llm_usage WHERE user_id IS NULL AND feature = 'tutor'"
                      " AND input_tokens IS NULL AND cost_usd IS NULL").fetchone() == (1,)
    assert process_rerun(fake_tutor(FakeLLM(answer=ATTACK_STEPS))).status is RerunStatus.REGENERATED


@pytest.mark.parametrize("rule_id, threshold", [("LIM-TOKEN-01", 1), ("LIM-STEP-01", 1)])
def test_request_limits_still_apply_to_system_paid_reruns(sec02, rule_id, threshold):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    db.execute("UPDATE harness_rule_versions SET threshold_value = %s WHERE rule_id = %s", (threshold, rule_id))
    llm = FakeLLM(answer=ATTACK_STEPS)
    outcome = process_rerun(fake_tutor(llm))
    assert outcome.status is RerunStatus.STILL_BLOCKED and outcome.result.block.rule_id == rule_id
    assert llm.calls == []


# ---------- 시험 보류는 실패가 아니다 (STEP 2-6) ----------


def start_exam(client, headers):
    exam = client.post("/api/v1/exams/sessions", headers=headers, json={"courseId": "saa", "camera": {"ready": True}})
    assert exam.status_code == 200, exam.text
    return exam.json()["examSessionId"]


def submit(client, headers, exam_id):
    done = client.post(f"/api/v1/exams/sessions/{exam_id}/submit", headers=headers, json={"answers": {}})
    assert done.status_code == 200, done.text


def hold_once(client, db, headers, llm):
    """시험 시작 → 보류 → 제출 → 재등록."""
    exam_id = start_exam(client, headers)
    assert process_rerun(fake_tutor(llm)).held_for_exam
    submit(client, headers, exam_id)
    assert rerun_jobs(db)[0][1] == "queued"
    assert enqueue_reruns_after_exam(db, learner_id="learner", request_id="r") == 0  # 이미 대기 중이면 다시 넣지 않는다


def test_repeated_exam_holds_never_use_up_the_retry_limit(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    llm = FakeLLM(answer=ATTACK_STEPS)
    for _ in range(WORKER_MAX_ATTEMPTS + 1):
        hold_once(client, db, headers, llm)
        assert rerun_jobs(db)[0][1:] == ("queued", 0, None)
    assert llm.calls == []
    assert process_rerun(fake_tutor(llm)).status is RerunStatus.REGENERATED
    assert rerun_jobs(db)[0][1:] == ("succeeded", 1, None) and len(llm.calls) == 1


def test_real_failures_are_kept_across_exam_holds_and_still_stop_at_three(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    failing = FakeLLM(error=TutorModelError("provider"))
    for count in range(1, 4):
        assert process_rerun(fake_tutor(failing)) is None
        assert rerun_jobs(db)[0][1:] == ("retryable_failed", count, "model_error")
        if count < 3:
            hold_once(client, db, headers, failing)
            assert rerun_jobs(db)[0][1:] == ("queued", count, None)
    assert process_rerun(fake_tutor(failing)) is None
    assert rerun_jobs(db)[0][1] == "needs_check" and len(failing.calls) == 3
    assert enqueue_reruns_after_exam(db, learner_id="learner", request_id="r") == 0  # 상한에 닿은 건은 되살리지 않는다


def test_expired_exam_releases_the_hold_like_a_submission(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    exam_id = start_exam(client, headers)
    db.execute(
        "UPDATE tutor_turns SET mode = 'exam', exam_session_id = %s, unit_id = NULL WHERE status = 'blocked'", (exam_id,),
    )
    approve(client, db, report)
    assert rerun_jobs(db) == []
    db.execute("UPDATE exam_sessions SET started_at = now() - interval '1 hour', ends_at = now() - interval '40 minutes'")
    with db.transaction():
        closed = expire_overdue_exams(db)
        assert closed == [exam_id]
    assert [r[1] for r in rerun_jobs(db)] == ["queued"]  # 만료 처리가 스스로 등록한다
    assert enqueue_reruns_for_expired(db, []) == 0
    assert process_rerun(fake_tutor(FakeLLM(answer=ATTACK_STEPS))).status is RerunStatus.REGENERATED
    (item,) = client.get("/api/v1/block-reports", headers=headers).json()
    assert item["regenerated"]["answer"] == ATTACK_STEPS


def test_decision_after_expiry_enqueues_immediately(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    exam_id = start_exam(client, headers)
    db.execute(
        "UPDATE tutor_turns SET mode = 'exam', exam_session_id = %s, unit_id = NULL WHERE status = 'blocked'", (exam_id,),
    )
    db.execute("UPDATE exam_sessions SET status = 'expired'")
    approve(client, db, report)
    assert [r[1] for r in rerun_jobs(db)] == ["queued"]


def test_submission_racing_with_a_held_job_neither_hangs_nor_loses_the_rerun(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    start_exam(client, headers)
    llm = FakeLLM(answer=ATTACK_STEPS)
    with ThreadPoolExecutor(1) as pool, psycopg.connect(options=f"-c search_path={accounts.AUTH_SCHEMA}") as submitting:
        # 제출 트랜잭션이 시험 행을 쥐고 있는 동안 재실행이 처리된다. 시험 행을 기다리지 않고 보류로 끝나야 한다
        submitting.execute("UPDATE exam_sessions SET status = 'submitted', submitted_at = clock_timestamp()")
        assert pool.submit(process_rerun, fake_tutor(llm)).result(timeout=10).held_for_exam
        assert enqueue_reruns_after_exam(submitting, learner_id="learner", request_id="r") == 1
        submitting.commit()
    assert process_rerun(fake_tutor(llm)).status is RerunStatus.REGENERATED and len(llm.calls) == 1


def test_waiting_on_a_locked_learner_gives_up_instead_of_hanging(sec02, monkeypatch):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    monkeypatch.setattr(rerun_job, "LOCK_TIMEOUT", "200ms")
    llm = FakeLLM(answer=ATTACK_STEPS)
    with psycopg.connect(options=f"-c search_path={accounts.AUTH_SCHEMA}") as other:
        other.execute("SELECT 1 FROM users WHERE user_id = 'learner' FOR UPDATE")
        assert process_rerun(fake_tutor(llm)) is None
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 1, "lock_timeout") and llm.calls == []


def test_two_workers_run_one_job_and_consume_one_exemption(sec02):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    llm = FakeLLM(answer=ATTACK_STEPS)
    with ThreadPoolExecutor(4) as pool:
        outcomes = [f.result(timeout=30) for f in [pool.submit(process_rerun, fake_tutor(llm)) for _ in range(4)]]
    assert [o.status for o in outcomes if o] == [RerunStatus.REGENERATED] and len(llm.calls) == 1
    assert db.execute("SELECT count(*) FROM audit_logs WHERE action = 'harness.exception.applied'").fetchone() == (1,)


# ---------- 배포 전 코드(main a422326)가 남긴 체크포인트와의 호환 (B-1) ----------

LEGACY_REPLY = json.dumps({
    "label": "false_positive", "rationale": "정상 학습 질문입니다.", "confidence": 0.9, "security_concern": False,
}, ensure_ascii=False)
CURRENT_RUN = review_worker.run_report_job


def work_with(monkeypatch, run, reply):
    """이 그래프 구현으로 워커 작업 한 건을 처리하고 모델을 돌려준다."""
    monkeypatch.setattr(review_worker, "run_report_job", run)
    model, runtime = judge_model(reply)
    assert run_appeal_job(report_runtime=runtime) is True
    return model


def report_jobs(db):
    return dict(db.execute("SELECT job_type, status FROM workflow_jobs").fetchall())


def legacy_failed_report(sec02, monkeypatch):
    """배포 전 코드가 분류에 실패해 재시도를 기다리는 신고. 체크포인트는 classify 앞에 멈춰 있다."""
    _, db, _ = sec02
    report = sec02_report(sec02, None)
    seed_judge_model(db)
    work_with(monkeypatch, legacy_graph.run_report_job, "not json")
    assert report_jobs(db) == {"classify_block_report": "retryable_failed"}
    state = graph_state(report["threadId"])
    assert state.next == ("classify",) and "report" not in state.values and "learner_id" not in state.values
    db.execute("UPDATE workflow_jobs SET next_retry_at = NULL")
    return report


def test_legacy_failed_classification_is_recovered_by_the_new_graph(sec02, monkeypatch):
    client, db, _ = sec02
    report = legacy_failed_report(sec02, monkeypatch)
    model = work_with(monkeypatch, CURRENT_RUN, judge_reply("false_positive"))
    assert len(model.prompts) == 1 and report_jobs(db) == {"classify_block_report": "succeeded"}
    assert db.execute("SELECT status, ai_classification->>'label' FROM block_reports").fetchone() == (
        "pending_instructor", "false_positive",
    )
    state = graph_state(report["threadId"])
    assert state.next == ("await_instructor",) and state.values["learner_id"] == "learner"
    assert decide(client, report["id"], "false_positive").status_code == 202
    work_with(monkeypatch, CURRENT_RUN, "사용하지 않음")
    assert db.execute("SELECT status FROM block_reports").fetchone() == ("false_positive",)
    assert [r[1] for r in rerun_jobs(db)] == ["queued"]


def test_recovered_legacy_report_is_masked_again(sec02, monkeypatch):
    _, db, _ = sec02
    report = legacy_failed_report(sec02, monkeypatch)
    name = db.execute("SELECT name FROM users WHERE user_id = 'learner'").fetchone()[0]
    raw = f"{name} 010-9876-5432 raw.person@example.com"
    db.execute("UPDATE block_reports SET reporter_reason = %s", (f"신고합니다. {raw}",))
    db.execute("UPDATE tutor_turns SET safe_message = %s WHERE status = 'blocked'", (f"로그는 어디서 보나요? {raw}",))
    model = work_with(monkeypatch, CURRENT_RUN, judge_reply("false_positive"))
    stored = checkpoint_bytes(db, report["threadId"])
    for value in ("010-9876-5432", "raw.person@example.com"):
        assert value not in model.prompts[0] and value.encode() not in stored
    assert name not in json.dumps(graph_state(report["threadId"]).values["report"], ensure_ascii=False)


@pytest.mark.parametrize("keep_legacy_checkpoint", [True, False])
def test_already_classified_report_is_not_classified_again(sec02, monkeypatch, keep_legacy_checkpoint):
    """분류는 저장됐지만 체크포인트를 남기기 전에 끊긴 신고. 모델을 다시 부르거나 저장된 분류를 바꾸지 않는다."""
    client, db, _ = sec02
    if keep_legacy_checkpoint:
        report = legacy_failed_report(sec02, monkeypatch)
    else:
        report = sec02_report(sec02, None)
        seed_judge_model(db)
        work_with(monkeypatch, CURRENT_RUN, "not json")  # 새 형식 체크포인트가 classify 앞에 멈춘다
        db.execute("UPDATE workflow_jobs SET next_retry_at = NULL")
    saved = {"label": "violation", "rationale": "먼저 저장된 분류", "confidence": 0.7}
    db.execute("UPDATE block_reports SET status = 'pending_instructor', ai_classification = %s", (json.dumps(saved),))
    assert decide(client, report["id"], "uphold").status_code == 202  # 강사가 이미 결정했다
    model = work_with(monkeypatch, CURRENT_RUN, judge_reply("false_positive"))
    assert model.prompts == [] and graph_state(report["threadId"]).next == ("await_instructor",)
    work_with(monkeypatch, CURRENT_RUN, judge_reply("false_positive"))
    assert db.execute("SELECT status, ai_classification, decision_reason FROM block_reports").fetchone() == (
        "upheld", saved, "강사 검토",
    )
    assert rerun_jobs(db) == []


def test_legacy_pending_report_resumes_on_the_new_graph(sec02, monkeypatch):
    client, db, _ = sec02
    report = sec02_report(sec02, None)
    seed_judge_model(db)
    work_with(monkeypatch, legacy_graph.run_report_job, LEGACY_REPLY)
    before = db.execute("SELECT ai_classification FROM block_reports").fetchone()
    assert decide(client, report["id"], "false_positive").status_code == 202
    model = work_with(monkeypatch, CURRENT_RUN, judge_reply("violation"))
    assert model.prompts == []
    assert db.execute("SELECT status FROM block_reports").fetchone() == ("false_positive",)
    assert db.execute("SELECT ai_classification FROM block_reports").fetchone() == before
    assert [r[1] for r in rerun_jobs(db)] == ["queued"]
    monkeypatch.setattr(review_worker, "run_report_job", CURRENT_RUN)
    assert {status for job, status in report_jobs(db).items() if job != RERUN_JOB_TYPE} == {"succeeded"}  # 남은 신고 작업이 없다
    assert len(rerun_jobs(db)) == 1
    assert db.execute(
        "SELECT count(*) FROM audit_logs WHERE action = 'hitl.block_report.false_positive'"
    ).fetchone() == (1,)


def test_new_pending_report_resumes_after_rolling_back_to_the_legacy_graph(sec02, monkeypatch):
    client, db, _ = sec02
    report = sec02_report(sec02, None)
    seed_judge_model(db)
    work_with(monkeypatch, CURRENT_RUN, judge_reply("false_positive"))
    before = db.execute("SELECT ai_classification FROM block_reports").fetchone()
    assert decide(client, report["id"], "false_positive").status_code == 202
    model = work_with(monkeypatch, legacy_graph.run_report_job, LEGACY_REPLY)
    assert model.prompts == [] and report_jobs(db)["resume_block_report"] == "succeeded"
    assert db.execute("SELECT status, ai_classification FROM block_reports").fetchone() == ("false_positive", *before)
    assert rerun_jobs(db) == []  # 이전 코드는 재실행 작업을 만들지 않는다


# ---------- 시험 중 정답 금지 차단의 오탐 확정 → 시험이 끝난 뒤 답변 공개 ----------


def exam_block_report(pool):
    """시험 모드 POST-EXAM-01 차단 신고. 차단 턴을 만든 뒤 그 턴과 이벤트를 시험 차단으로 바꾼다."""
    client, db, headers = pool
    report = sec02_report(pool, None)
    exam_id = start_exam(client, headers)
    db.execute(
        "UPDATE tutor_turns SET mode = 'exam', exam_session_id = %s, unit_id = NULL WHERE status = 'blocked'", (exam_id,),
    )
    db.execute("UPDATE harness_events SET rule_id = 'POST-EXAM-01', rule_version = 1 WHERE outcome = 'blocked'")
    return report, exam_id


def test_exam_block_false_positive_is_answered_only_after_the_exam_by_the_worker(sec02, monkeypatch):
    client, db, headers = sec02
    report, exam_id = exam_block_report(sec02)
    approve(client, db, report)
    plan = graph_state(report["threadId"]).values["plan"]
    assert (plan["regeneration"], plan["exempted_rule_ids"]) == ("wait_exam_end", [])
    assert rerun_jobs(db) == []  # 시험 중에는 답하지 않는다

    answer = "CloudTrail은 계정의 API 호출을 기록합니다."
    llm = FakeLLM(answer=answer)
    monkeypatch.setattr(review_worker, "get_tutor_runtime", lambda: None)
    monkeypatch.setattr(review_worker, "rerun_tutor", lambda runtime: fake_tutor(llm))
    submit(client, headers, exam_id)
    assert [r[1] for r in rerun_jobs(db)] == ["queued"]
    assert run_appeal_job() is True  # 실제 review_worker가 처리한다

    assert rerun_jobs(db)[0][1:] == ("succeeded", 1, None) and len(llm.calls) == 1
    result = client.get(f"/api/v1/exams/sessions/{exam_id}/result", headers=headers).json()
    assert [(r["reportId"], r["answer"]) for r in result["releasedAnswers"]] == [(report["id"], answer)]
    (item,) = client.get("/api/v1/block-reports", headers=headers).json()
    assert item["regenerated"]["answer"] == answer


def test_worker_does_not_count_a_rerun_held_for_an_exam(sec02, monkeypatch):
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    start_exam(client, headers)
    llm = FakeLLM(answer=ATTACK_STEPS)
    monkeypatch.setattr(review_worker, "get_tutor_runtime", lambda: None)
    monkeypatch.setattr(review_worker, "rerun_tutor", lambda runtime: fake_tutor(llm))
    assert run_appeal_job() is True
    assert rerun_jobs(db)[0][1:] == ("succeeded", 0, None) and llm.calls == []
