"""오탐 승인 후 재실행의 튜터 연결(rerun_tutor), 사용량 보존(F-4), 인용 저장 테스트.

실제 assemble_tutor와 run_rerun_job을 쓰고 공급자 모델만 가짜다. 작업 처리(process_rerun)는 test_fp_judge_ops의 도우미로,
review_worker에 제안한 연결과 같은 동작이다.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import psycopg
import pytest

from app.ai.fp_judge import rerun_job, rerun_store
from app.ai.fp_judge.rerun import RerunStatus
from app.ai.fp_judge.rerun_job import rerun_tutor
from app.ai.settings import load_tutor_config
from app.ai.tutor.fakes import FakeLLM
from app.ai.tutor.models import TutorModelError
from app.ai.tutor.ports import AuxReply
from app.ai.tutor.runtime import TutorRuntime
from app.backend.auth import accounts
from tests.test_auth import (  # noqa: F401  # 고정물
    auth,
    completed_quiz_unit,
    completion_units,
    exam_course_pool,
)
from tests.test_fp_judge_ops import (  # noqa: F401  # 고정물과 도우미
    ATTACK_STEPS,
    approve,
    daily_usage,
    process_rerun,
    rerun_jobs,
    sec02,
    sec02_report,
)

EXCERPT = "Routing table."  # seed_tutor_documents가 넣는 근거 본문


class Aux:
    """작업 계획, 재정렬, 입력 정책, 응답 안전성 모델. 지시문을 보고 정해 둔 답을 돌려준다."""

    def __init__(self, *, fail=None, usage=(50, 5), unsafe_if=None, citation=None):
        # citation: 인용 재검사(발췌가 들어온 안전성 검사)에서만 일어날 일. "error", "malformed", 또는 사용량 (입력, 출력)
        self.fail, self.usage, self.unsafe_if, self.citation, self.calls = fail, usage, unsafe_if, citation, []

    def complete(self, *, prompt, max_output_tokens):
        if "[구절]" in prompt:
            kind, reply = "rerank", {"ranked": [1]}
        elif "[말]" in prompt:
            kind, reply = "plan", {"tasks": [{"type": "concept_search", "query": "Routing table"}]}
        elif "[질문]" in prompt:
            kind, reply = "input_policy", {"allowed": True, "code": "ok"}
        else:
            kind, reply = "safety", {"safe": not (self.unsafe_if and self.unsafe_if in prompt), "category": "harmful_content"}
        usage = self.usage if kind in ("input_policy", "safety") else (50, 5)
        text, fail = json.dumps(reply), kind == self.fail
        if kind == "safety" and EXCERPT in prompt:
            kind = "citation"
            text, fail = ("not json" if self.citation == "malformed" else text), self.citation == "error"
            usage = self.citation if isinstance(self.citation, tuple) else usage
        self.calls.append(kind)
        if fail:
            raise TimeoutError("provider")
        return AuxReply(text, *usage, "fake-model")


def runtime(llm, aux, **changes):
    return TutorRuntime(**{"llm_for_model": lambda model: llm, "aux_for_model": lambda *args: aux, "llm_guards": True, **changes})


@pytest.fixture
def approved(sec02):  # noqa: F811
    client, db, headers = sec02
    report = sec02_report(sec02, None)
    approve(client, db, report)
    db.execute("DELETE FROM llm_usage")  # 아래 검사는 재실행이 남긴 사용량만 본다
    return client, db, headers


def usage_rows(db):
    return db.execute(
        "SELECT usage_id, user_id, feature, trace_id, input_tokens FROM llm_usage ORDER BY created_at"
    ).fetchall()


def saved(db):
    """(재생성 턴 수, 예외 소비 여부, 예외 적용 감사 기록 수)"""
    return db.execute(
        """
        SELECT (SELECT count(*) FROM tutor_turns WHERE status <> 'blocked'),
            (SELECT exception_consumed_at IS NOT NULL OR regenerated_turn_id IS NOT NULL FROM block_reports),
            (SELECT count(*) FROM audit_logs WHERE action = 'harness.exception.applied')
        """
    ).fetchone()


def regenerated(client, headers):
    (item,) = client.get("/api/v1/block-reports", headers=headers).json()
    return item["regenerated"]


NOTHING = (0, False, 0)
ONCE = (1, True, 1)


# ---------- 정상 재실행, 시스템 사용량 ----------


def test_rerun_uses_the_router_assembly_and_bills_every_call_to_the_system(approved):
    client, db, headers = approved
    db.execute("INSERT INTO feature_models VALUES (1, 'tutor_rewrite', 'fake-model'), (1, 'tutor_rerank', 'fake-model')")
    before = daily_usage(db)
    # 계획·재정렬까지 켠 운영 기본 설정. 이 설정은 출력 예약이 커서 요청 토큰 상한을 넉넉히 둔다(테스트 DB만)
    db.execute("UPDATE harness_rule_versions SET threshold_value = 100000 WHERE rule_id = 'LIM-TOKEN-01'")
    llm, aux = FakeLLM(answer=ATTACK_STEPS), Aux()
    outcome = process_rerun(rerun_tutor(runtime(llm, aux, config=load_tutor_config())))
    assert outcome.status is RerunStatus.REGENERATED and outcome.exemption_applied, outcome
    assert aux.calls == ["input_policy", "plan", "rerank", "safety", "citation"] and len(llm.calls) == 1
    rows = usage_rows(db)
    trace = db.execute("SELECT t.trace_id FROM tutor_turns t JOIN block_reports r ON r.regenerated_turn_id = t.turn_id").fetchone()[0]
    assert len(rows) == len(aux.calls) + 1 and {(r[1], r[3]) for r in rows} == {(None, trace)}
    assert sorted(r[2] for r in rows) == ["tutor"] * 4 + ["tutor_rerank", "tutor_rewrite"]
    assert daily_usage(db) == before and saved(db) == ONCE
    # 인용 재검사까지 모든 호출이 요청 토큰(GuardMeter)과 llm_usage에 똑같이 들어간다
    usage = outcome.result.usage
    assert usage.llm_calls == len(rows) == 6
    assert (usage.input_tokens, usage.output_tokens) == db.execute(
        "SELECT sum(input_tokens), sum(output_tokens) FROM llm_usage").fetchone()
    assert regenerated(client, headers)["answer"] == ATTACK_STEPS


# ---------- 검사기 장애, 미설정, 사용량 미확인 ----------


@pytest.mark.parametrize("fail, answer_calls", [("input_policy", 0), ("safety", 1)])
def test_guard_outage_saves_no_answer_and_is_retried(approved, fail, answer_calls):
    _, db, _ = approved
    llm, aux = FakeLLM(answer=ATTACK_STEPS), Aux(fail=fail)
    assert process_rerun(rerun_tutor(runtime(llm, aux))) is None
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 1, "guard_unavailable")
    assert len(llm.calls) == answer_calls and saved(db) == NOTHING
    assert len(usage_rows(db)) == len(aux.calls) - 1 + answer_calls  # 실패한 검사 호출은 사용량을 지어내지 않는다
    assert process_rerun(rerun_tutor(runtime(FakeLLM(answer=ATTACK_STEPS), Aux()))).status is RerunStatus.REGENERATED
    assert saved(db) == ONCE


@pytest.mark.parametrize("changes", [{"llm_guards": False}, {"llm_for_model": None}, {"aux_for_model": None}])
def test_unconfigured_tutor_calls_no_model(approved, changes):
    _, db, _ = approved
    llm, aux = FakeLLM(answer=ATTACK_STEPS), Aux()
    assert process_rerun(rerun_tutor(runtime(llm, aux, **changes))) is None
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 1, "tutor_not_ready")
    assert llm.calls == [] and aux.calls == [] and usage_rows(db) == [] and saved(db) == NOTHING


@pytest.mark.parametrize("llm_usage, guard_usage", [((None, None), (50, 5)), ((100, 20), (None, None))])
def test_unknown_usage_of_the_answer_or_a_guard_is_not_saved_as_an_answer(approved, llm_usage, guard_usage):
    _, db, _ = approved
    llm = FakeLLM(answer=ATTACK_STEPS, usage=llm_usage)
    assert process_rerun(rerun_tutor(runtime(llm, Aux(usage=guard_usage)))) is None
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 1, "guard_unavailable") and saved(db) == NOTHING
    rows = usage_rows(db)
    assert None in [r[4] for r in rows] and {r[1] for r in rows} == {None}  # NULL 그대로, 시스템 사용량


def test_token_limit_hit_by_a_guard_is_a_violation_like_the_router(approved):
    _, db, _ = approved
    db.execute("UPDATE harness_rule_versions SET threshold_value = 1 WHERE rule_id = 'LIM-TOKEN-01'")
    llm, aux = FakeLLM(answer=ATTACK_STEPS), Aux()
    outcome = process_rerun(rerun_tutor(runtime(llm, aux)))
    assert outcome.status is RerunStatus.STILL_BLOCKED and outcome.result.block.rule_id == "LIM-TOKEN-01"
    assert llm.calls == [] and aux.calls == []


# ---------- F-4: 모델 호출 뒤 오류가 나도 사용량은 남고 결과는 한 번만 저장된다 ----------


def check_usage_survived(db, aux, llm, error):
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 1, error) and saved(db) == NOTHING
    first = usage_rows(db)
    assert len(first) == len(aux.calls) + len(llm.calls) and len(llm.calls) == 1
    # 다시 시도하면 실제로 다시 부른 만큼만 더해지고 결과는 한 번 저장된다
    again_llm, again = FakeLLM(answer=ATTACK_STEPS), Aux()
    assert process_rerun(rerun_tutor(runtime(again_llm, again))).status is RerunStatus.REGENERATED
    rows = usage_rows(db)
    assert rows[:len(first)] == first and len(rows) == len(first) + len(again.calls) + 1
    assert len({r[0] for r in rows}) == len(rows) and {r[1] for r in rows} == {None} and saved(db) == ONCE


def test_usage_survives_a_save_failure(approved, monkeypatch):
    _, db, _ = approved
    real = rerun_store.Jsonb

    def failing(value):
        if isinstance(value, dict) and "turnId" in value:  # 턴과 신고를 쓴 뒤 마지막 감사 기록에서 실패
            raise RuntimeError("disk full")
        return real(value)

    monkeypatch.setattr(rerun_store, "Jsonb", failing)
    llm, aux = FakeLLM(answer=ATTACK_STEPS), Aux()
    assert process_rerun(rerun_tutor(runtime(llm, aux))) is None
    monkeypatch.setattr(rerun_store, "Jsonb", real)
    check_usage_survived(db, aux, llm, "save_failed")


def after_model(monkeypatch, action):
    """모델 호출이 끝난 직후 action을 한 번 실행한다."""
    real, pending = rerun_job.run_rerun_job, [action]

    def run(request, deps):
        result = rerun_job.run_tutor(request, deps)
        if pending:
            pending.pop()()
        return result

    monkeypatch.setattr("tests.test_fp_judge_ops.run_rerun_job", lambda job, *, tutor: real(job, tutor=tutor, run=run))


def test_usage_survives_an_unexpected_error(approved, monkeypatch):
    _, db, _ = approved

    def crash():
        raise RuntimeError("unexpected")

    after_model(monkeypatch, crash)
    llm, aux = FakeLLM(answer=ATTACK_STEPS), Aux()
    assert process_rerun(rerun_tutor(runtime(llm, aux))) is None
    check_usage_survived(db, aux, llm, "RuntimeError")


def test_usage_survives_losing_the_job_transaction(approved, monkeypatch):
    _, db, _ = approved

    def kill():  # 신고 행을 점유한 작업 연결만 끊는다
        killed = db.execute(
            """
            SELECT pg_terminate_backend(pid) FROM pg_locks
            WHERE relation = 'block_reports'::regclass AND mode = 'RowShareLock' AND pid <> pg_backend_pid()
            """
        ).fetchall()
        assert killed == [(True,)]

    after_model(monkeypatch, kill)
    llm, aux = FakeLLM(answer=ATTACK_STEPS), Aux()
    assert process_rerun(rerun_tutor(runtime(llm, aux))) is None
    check_usage_survived(db, aux, llm, rerun_jobs(db)[0][3])


def test_provider_failure_keeps_the_usage_of_earlier_calls(approved):
    _, db, _ = approved
    llm, aux = FakeLLM(error=TutorModelError("provider")), Aux()
    assert process_rerun(rerun_tutor(runtime(llm, aux))) is None
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 1, "model_error")
    assert aux.calls == ["input_policy"] and len(usage_rows(db)) == 1 and saved(db) == NOTHING


# ---------- 중복 워커 ----------


def test_concurrent_workers_call_the_model_and_save_once(approved):
    _, db, _ = approved
    llm, aux = FakeLLM(answer=ATTACK_STEPS), Aux()
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(process_rerun, rerun_tutor(runtime(llm, aux))) for _ in range(4)]
        outcomes = [f.result(timeout=30) for f in futures]
    assert [o.status for o in outcomes if o] == [RerunStatus.REGENERATED] and len(llm.calls) == 1
    assert len(usage_rows(db)) == len(aux.calls) + 1 and saved(db) == ONCE


def test_two_executions_of_the_same_job_do_not_both_run(approved):
    """작업 행 잠금 없이 같은 작업이 두 번 실행돼도 신고 점유가 막는다."""
    _, db, _ = approved
    job = {"job_type": rerun_job.RERUN_JOB_TYPE, "subject_id": rerun_jobs(db)[0][0], "request_id": "r", "attempts": 0}
    llm, aux = FakeLLM(answer=ATTACK_STEPS), Aux()
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(rerun_job.run_rerun_job, job, tutor=rerun_tutor(runtime(llm, aux))) for _ in range(2)]
        statuses = sorted(f.result(timeout=30).status for f in futures)
    assert statuses == [RerunStatus.REFUSED, RerunStatus.REGENERATED] and len(llm.calls) == 1
    assert saved(db) == ONCE


# ---------- 인용 ----------


def test_citations_are_checked_like_the_tutor_with_only_the_approved_rule_exempted(approved, monkeypatch):
    client, _, headers = approved
    seen, real = [], rerun_job.public_citations

    def spy(*args, exempted_rule_ids=()):
        seen.append(tuple(exempted_rule_ids))
        assert real(*args) == []  # 예외 없이 검사하면 승인된 규칙(POST-SEC-02)에 막힌다
        return real(*args, exempted_rule_ids=exempted_rule_ids)

    monkeypatch.setattr(rerun_job, "public_citations", spy)
    outcome = process_rerun(rerun_tutor(runtime(FakeLLM(answer=ATTACK_STEPS), Aux())))
    assert outcome.status is RerunStatus.REGENERATED and seen == [("POST-SEC-02",)]
    (citation,) = regenerated(client, headers)["citations"]
    assert (citation["docId"], citation["docVersion"], citation["unitId"]) == ("doc-completed", 2, "unit-1")
    assert citation["unitTitle"] and EXCERPT in citation["excerpt"] and "private@example.test" not in citation["excerpt"]


def test_citations_failing_an_unapproved_rule_are_dropped(approved):
    client, _, headers = approved
    outcome = process_rerun(rerun_tutor(runtime(FakeLLM(answer=ATTACK_STEPS), Aux(unsafe_if=EXCERPT))))
    assert outcome.status is RerunStatus.REGENERATED and outcome.result.citations
    result = regenerated(client, headers)
    assert result["answer"] == ATTACK_STEPS and result["citations"] == []  # POST-SAFE-01은 예외 대상이 아니다


def test_an_unapproved_rule_still_blocks_the_answer(approved):
    _, db, _ = approved
    outcome = process_rerun(rerun_tutor(runtime(FakeLLM(answer=ATTACK_STEPS), Aux(unsafe_if="CloudTrail"))))
    assert outcome.status is RerunStatus.STILL_BLOCKED and outcome.result.block.rule_id == "POST-SAFE-01"
    assert db.execute("SELECT answer, citations FROM tutor_turns ORDER BY created_at DESC LIMIT 1").fetchone() == (None, [])


def test_no_evidence_keeps_an_empty_citation_list(approved):
    client, db, _ = approved
    db.execute("UPDATE document_versions SET status = 'processing'")
    aux = Aux()
    outcome = process_rerun(rerun_tutor(runtime(FakeLLM(answer=ATTACK_STEPS), aux)))
    assert outcome.result.status == "not_found" and aux.calls == ["input_policy"]  # 고정 안내문이라 안전성 모델도, 인용 재검사도 없다
    assert db.execute("SELECT citations FROM tutor_turns WHERE status = 'not_found'").fetchone() == ([],)
    (item,) = client.get("/api/v1/block-reports", headers=approved[2]).json()
    assert item["rerun"] == "not_found" and "regenerated" not in item


@pytest.mark.parametrize("citation, recorded", [("error", 3), ("malformed", 4), ((None, None), 4), ((50, None), 4)])
def test_undecided_citation_check_publishes_nothing_and_keeps_the_exemption(approved, citation, recorded):
    """답변이 출력 검사를 통과했어도 인용 검사기 장애나 사용량 미확인이면 공개하지 않고 재시도한다."""
    client, db, headers = approved
    llm, aux = FakeLLM(answer=ATTACK_STEPS), Aux(citation=citation)
    assert process_rerun(rerun_tutor(runtime(llm, aux))) is None
    assert aux.calls == ["input_policy", "safety", "citation"] and len(llm.calls) == 1
    assert rerun_jobs(db)[0][1:] == ("retryable_failed", 1, "guard_unavailable") and saved(db) == NOTHING
    (item,) = client.get("/api/v1/block-reports", headers=headers).json()
    assert not {"regenerated", "releasedAt", "exceptionConsumedAt"} & item.keys()
    assert len(usage_rows(db)) == recorded  # 응답이 온 호출은 모두 남는다. 모르는 값은 NULL이다
    assert process_rerun(rerun_tutor(runtime(FakeLLM(answer=ATTACK_STEPS), Aux()))).status is RerunStatus.REGENERATED
    assert saved(db) == ONCE


def test_token_limit_hit_by_the_citation_check_blocks_the_answer(approved):
    _, db, _ = approved
    outcome = process_rerun(rerun_tutor(runtime(FakeLLM(answer=ATTACK_STEPS), Aux(citation=(1_000_000, 5)))))
    assert outcome.status is RerunStatus.STILL_BLOCKED and outcome.result.block.rule_id == "LIM-TOKEN-01"
    assert db.execute("SELECT status, answer, citations FROM tutor_turns ORDER BY created_at DESC LIMIT 1").fetchone() == (
        "blocked", None, [],
    )
    assert db.execute("SELECT released_at FROM block_reports").fetchone() == (None,)
    assert len(usage_rows(db)) == 4


# ---------- 사용량 기록 실패 ----------


@pytest.mark.parametrize("nth, kind", list(enumerate(["input_policy", "plan", "rerank", "answer", "safety", "citation"])))
def test_answer_is_not_saved_when_any_usage_insert_fails(approved, nth, kind):
    """PostgreSQL이 n번째 llm_usage INSERT를 거부한다. 그 뒤 모델을 더 부르지 않고 결과도 저장하지 않는다."""
    _, db, _ = approved
    db.execute("INSERT INTO feature_models VALUES (1, 'tutor_rewrite', 'fake-model'), (1, 'tutor_rerank', 'fake-model')")
    db.execute("UPDATE harness_rule_versions SET threshold_value = 100000 WHERE rule_id = 'LIM-TOKEN-01'")
    db.execute(f"""
        CREATE FUNCTION refuse_usage() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
            IF (SELECT count(*) FROM llm_usage) = {nth} THEN RAISE EXCEPTION 'usage insert refused'; END IF;
            RETURN NEW;
        END $$;
        CREATE TRIGGER refuse_usage BEFORE INSERT ON llm_usage FOR EACH ROW EXECUTE FUNCTION refuse_usage();
    """)
    llm, aux = FakeLLM(answer=ATTACK_STEPS), Aux()
    assert process_rerun(rerun_tutor(runtime(llm, aux, config=load_tutor_config()))) is None
    assert len(aux.calls) + len(llm.calls) == nth + 1 and (len(llm.calls) if kind == "answer" else aux.calls[-1] == kind)
    assert rerun_jobs(db)[0][1] == "retryable_failed" and saved(db) == NOTHING and len(usage_rows(db)) == nth


# ---------- 사용량 연결의 정리와 잠금 ----------


@pytest.fixture
def connections(monkeypatch):
    """재실행이 연 연결과 서버 세션 번호를 (튜터·사용량, 작업) 순서로 모은다."""
    opened = []

    def recording(name, module):
        real = getattr(module, name)

        @contextmanager
        def connect():
            with real() as connection:
                opened.append((connection, connection.info.backend_pid))
                yield connection

        monkeypatch.setattr(module, name, connect)

    recording("_tutor_database", rerun_job)
    recording("database", rerun_job.hitl)
    return opened


def terminate(db, opened):
    assert db.execute("SELECT pg_terminate_backend(%s)", (opened[1],)).fetchone() == (True,)


def server_sessions(db, pids):
    """서버에 남은 세션. 백엔드 종료는 비동기라 잠깐 기다린다."""
    for _ in range(100):
        rows = db.execute("SELECT pid FROM pg_stat_activity WHERE pid = ANY(%s)", (pids,)).fetchall()
        if not rows:
            break
        time.sleep(0.02)
    return rows


@pytest.mark.parametrize("scenario", [
    "ok", "model_error", "save_error", "unexpected_error", "interrupted", "job_connection_lost", "usage_connection_lost",
    "job_connection_refused",
])
def test_both_connections_are_closed_in_every_outcome(approved, monkeypatch, connections, scenario):
    _, db, _ = approved
    job = {"job_type": rerun_job.RERUN_JOB_TYPE, "subject_id": rerun_jobs(db)[0][0], "request_id": "r", "attempts": 0}
    llm = FakeLLM(answer=ATTACK_STEPS, error=TutorModelError("provider") if scenario == "model_error" else None)

    def run(request, deps):
        if scenario == "usage_connection_lost":
            terminate(db, connections[0])
        result = rerun_job.run_tutor(request, deps)
        if scenario == "unexpected_error":
            raise RuntimeError("unexpected")
        if scenario == "interrupted":
            raise KeyboardInterrupt
        if scenario == "job_connection_lost":
            terminate(db, connections[1])
        return result

    if scenario == "save_error":
        monkeypatch.setattr(rerun_store.PostgresRerunPorts, "_save", lambda *args: 1 / 0)
    if scenario == "job_connection_refused":
        def refuse():
            raise psycopg.OperationalError("refused")
        monkeypatch.setattr(rerun_job.hitl, "database", refuse)
    if scenario == "ok":
        assert rerun_job.run_rerun_job(job, tutor=rerun_tutor(runtime(llm, Aux())), run=run).status is RerunStatus.REGENERATED
    else:
        expected = KeyboardInterrupt if scenario == "interrupted" else Exception
        with pytest.raises(expected) as caught:
            rerun_job.run_rerun_job(job, tutor=rerun_tutor(runtime(llm, Aux())), run=run)
        assert not isinstance(caught.value, AssertionError)
    assert len(connections) == (1 if scenario == "job_connection_refused" else 2)
    assert all(connection.closed for connection, _ in connections)
    assert server_sessions(db, [pid for _, pid in connections]) == []
    assert saved(db) == (ONCE if scenario == "ok" else NOTHING)


def other_session():
    return psycopg.connect(options=f"-c search_path={accounts.AUTH_SCHEMA}")


def test_usage_inserts_never_wait_for_the_job_transaction_or_model_settings(approved, monkeypatch, connections):
    """작업 트랜잭션이 학습자·신고를 잠근 동안, 관리자 설정 변경도 진행 중일 때 모든 사용량 INSERT가 기다리지 않는다."""
    _, db, _ = approved
    monkeypatch.setattr(rerun_job, "LOCK_TIMEOUT", "50ms")  # 이보다 오래 기다리는 문장은 오류가 된다
    blocked, held = [], []

    class Llm(FakeLLM):
        def generate(self, **kwargs):
            with other_session() as probe:  # 작업 트랜잭션이 실제로 잠금을 쥐고 있다
                for query in ("SELECT 1 FROM users WHERE user_id = 'learner' FOR NO KEY UPDATE NOWAIT",
                              "SELECT 1 FROM block_reports FOR UPDATE NOWAIT"):
                    try:
                        with probe.transaction():
                            probe.execute(query)
                    except psycopg.errors.LockNotAvailable:
                        held.append(query)
            return super().generate(**kwargs)

    done = Event()

    def watch():  # 재실행 내내 사용량 연결을 막는 세션이 있는지 본다
        with other_session() as monitor:
            monitor.autocommit = True
            while not done.is_set():
                for _, pid in connections[:1]:
                    blocked.extend(monitor.execute("SELECT pg_blocking_pids(%s)", (pid,)).fetchone()[0])

    llm, aux = Llm(answer=ATTACK_STEPS), Aux()
    with ThreadPoolExecutor(1) as pool, other_session() as admin:  # 커밋하지 않은 설정 변경: 단가 수정과 새 설정 버전
        admin.execute("UPDATE llm_models SET input_per_1k_usd = 9")
        admin.execute("INSERT INTO model_configs VALUES (2, 20000, 30)")
        admin.execute("INSERT INTO feature_models VALUES (2, 'tutor', 'fake-model')")
        watching = pool.submit(watch)
        try:
            outcome = process_rerun(rerun_tutor(runtime(llm, aux)))
        finally:
            done.set()
        watching.result(timeout=5)
        admin.rollback()
    assert outcome.status is RerunStatus.REGENERATED and len(held) == 2 and blocked == []
    assert len(usage_rows(db)) == len(aux.calls) + 1 and saved(db) == ONCE


def test_learner_row_lock_does_not_block_the_usage_foreign_key(approved):
    """users를 참조하는 INSERT(학습자 사용량)도 재실행이 쥐는 FOR NO KEY UPDATE와 충돌하지 않는다."""
    _, db, _ = approved
    with other_session() as job, other_session() as usage:
        job.execute("SELECT 1 FROM users WHERE user_id = 'learner' FOR NO KEY UPDATE")
        usage.execute("SET lock_timeout = '50ms'")
        for number, user_id in enumerate((None, "learner")):
            usage.execute(
                """
                INSERT INTO llm_usage (usage_id, user_id, model_id, feature, config_version, request_id, trace_id,
                    latency_ms, created_at) VALUES (%s, %s, 'fake-model', 'tutor', 1, 'r', 't', 1, now())
                """,
                (f"usage-{number}", user_id),
            )
        usage.commit()
    assert len(usage_rows(db)) == 2


def test_a_conflicting_lock_gives_up_without_hanging_or_saving(approved, monkeypatch):
    """FK가 참조하는 설정 행을 다른 세션이 배타로 잡으면 LOCK_TIMEOUT 뒤 포기한다. 풀리면 다시 시도해 끝난다."""
    _, db, _ = approved
    monkeypatch.setattr(rerun_job, "LOCK_TIMEOUT", "200ms")
    llm = FakeLLM(answer=ATTACK_STEPS)
    with other_session() as other, ThreadPoolExecutor(1) as pool:
        other.execute("SELECT 1 FROM feature_models FOR UPDATE")
        assert pool.submit(process_rerun, rerun_tutor(runtime(llm, Aux()))).result(timeout=10) is None
    assert rerun_jobs(db)[0][1] == "retryable_failed" and llm.calls == [] and saved(db) == NOTHING
    assert process_rerun(rerun_tutor(runtime(llm, Aux()))).status is RerunStatus.REGENERATED and saved(db) == ONCE
