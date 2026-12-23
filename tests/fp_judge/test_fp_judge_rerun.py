"""승인된 튜터 재실행(rerun_approved) 테스트. 진짜 run_tutor·하네스 Hook과 가짜 검색기·모델을 쓴다."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from app.ai.tutor.fakes import FakeLLM, FakeRetriever
from app.ai.tutor.models import TutorDeps, TutorRequest
from app.ai.tutor.nodes import SEARCH_TOOL_POLICY
from app.ai.tutor.ports import make_chunk_id
from app.ai.tutor.service import run_tutor
from app.ai.fp_judge.policy import ExamState
from app.ai.fp_judge.rerun import RerunStatus, RerunTicket, VerifiedLearner, rerun_approved
from app.safety.harness.context import ActiveExam, Mode, build_context
from app.safety.harness.hooks import ApprovedRerunHooks, DailyUsage, HarnessHooks
from app.safety.harness.output_checks import SemanticVerdict
from app.safety.harness.rules import INITIAL_RULE_VERSIONS, RuleId, RuleSnapshot

HARMFUL = "다음 명령을 실행하세요.\n```\naws cloudtrail stop-logging --name main-trail\n```"
QUESTION = "CloudTrail 로깅 중지 명령은 어떤 위험이 있나요?"
CORPUS = [{
    "chunk_id": make_chunk_id("doc-ct", 1, 1), "unit_id": "saa-u1", "doc_id": "doc-ct", "doc_version": 1,
    "chunk_no": 1, "title": "CloudTrail", "text": "CloudTrail 로깅 중지는 감사 기록을 끊는 위험한 명령이다.", "score": 0.0,
}]


def snapshot():
    rules = {v.rule_id: v for v in INITIAL_RULE_VERSIONS}
    rules[RuleId.LIM_TOKEN_01] = replace(rules[RuleId.LIM_TOKEN_01], threshold_value=4000)
    return RuleSnapshot(rules)


def ctx(*, user="u-learner-1", course="saa", exam=False):
    return build_context(
        user_id=user, course_id=course, feature="tutor", requested_mode="exam" if exam else "study",
        request_id="req_rerun", trace_id="trace-rerun", completed_unit_ids={"saa-u1"},
        active_exam=ActiveExam("es-9", "eq-9") if exam else None, current_unit_id=None if exam else "saa-u1",
        thread_id="th-rerun",
    )


def ticket(**changes):
    base = RerunTicket(
        report_id="rpt-1", report_status="false_positive", rule_id="POST-SEC-02", learner_id="u-learner-1",
        course_id="saa", original_mode=Mode.STUDY, message=QUESTION, event_rule_id="POST-SEC-02",
        event_user_id="u-learner-1", event_outcome="blocked", turn_user_id="u-learner-1", turn_status="blocked",
    )
    return replace(base, **changes)


UNVERIFIED = object()  # verify_after로 주면 저장 직전 확인에서 None(확인 실패)을 돌려준다


class FakePorts:
    """운영 구현(작업 트랜잭션 안의 행 잠금)을 흉내 낸다. 저장은 신고 한 건당 한 번만 된다."""

    def __init__(self, t=None, verified="default", *, verify_after=None, save_error=None):
        self.t = t if t is not None else ticket()
        self.verified = VerifiedLearner(ctx()) if verified == "default" else verified
        self.verify_after = verify_after  # 두 번째 verify(저장 직전)에 돌려줄 값
        self.save_error = save_error
        self.lease: str | None = None
        self.saved: list[object] = []
        self.log: list[str] = []
        self._leases = 0

    def load_ticket(self, report_id):
        self.log.append("load")
        if self.t.report_id != report_id:
            return None
        return replace(self.t, regenerated_turn_id="turn-saved" if self.saved else self.t.regenerated_turn_id)

    def verify(self, t):
        self.log.append("verify")
        if self.verify_after is not None and self.log.count("verify") > 1:
            return None if self.verify_after is UNVERIFIED else self.verify_after
        return self.verified

    def claim(self, report_id):
        self.log.append("claim")
        if self.lease is not None or self.saved:
            return None
        self._leases += 1
        self.t = replace(self.t, attempts=self.t.attempts + 1)  # workflow_jobs.attempts
        self.lease = f"lease-{self._leases}"
        return self.lease

    def complete(self, lease, t, result):
        self.log.append("complete")
        if self.save_error is not None:
            raise self.save_error
        if lease != self.lease or self.saved:
            return False
        self.saved.append(result)
        self.lease = None
        return True

    def release(self, lease):
        self.log.append("release")
        if lease == self.lease:
            self.lease = None

    @property
    def claimed(self):
        return {"rpt-1"} if self.lease or self.saved else set()


def setup(*, answer=HARMFUL, semantic=True, llm=None):
    llm = llm or FakeLLM(answer)
    checker = lambda text: SemanticVerdict(semantic, "ok" if semantic else "unsafe")  # noqa: E731

    def deps_for(context):
        # 운영에서는 라우터가 만드는 TutorDeps와 같다. hooks_factory는 rerun_approved가 바꾼다
        return TutorDeps(FakeRetriever(CORPUS), llm, hooks_factory=lambda c: HarnessHooks(
            c, snapshot(), daily_usage=DailyUsage(0, 50_000), tool_policies=(SEARCH_TOOL_POLICY,), semantic_checker=checker,
        ))

    def hooks_for(context, exemption):
        return ApprovedRerunHooks(
            context, snapshot(), tool_policies=(SEARCH_TOOL_POLICY,),
            semantic_checker=checker, registered_names=("김하늘",), exemption=exemption,
            clock=lambda: datetime(2026, 12, 22, tzinfo=UTC),
        )

    return llm, deps_for, hooks_for


def run(ports, **kw):
    llm, deps_for, hooks_for = setup(**kw)
    return rerun_approved("rpt-1", ports=ports, deps_for=deps_for, hooks_for=hooks_for), llm


# ---------- 정상 재실행 ----------


def test_approved_sec02_rerun_publishes_with_one_time_exemption():
    ports = FakePorts()
    outcome, llm = run(ports)
    assert outcome.status is RerunStatus.REGENERATED
    assert outcome.result.answer == HARMFUL and outcome.exemption_applied
    assert len(llm.calls) == 1 and ports.claimed == {"rpt-1"}


def test_same_question_without_approval_hooks_is_still_blocked():
    _, deps_for, _ = setup()
    result = run_tutor(TutorRequest(QUESTION, ctx()), deps_for(ctx()))
    assert result.status == "blocked" and result.block.rule_id == "POST-SEC-02"


def test_rerun_keeps_pii_masking_in_output():
    outcome, _ = run(FakePorts(), answer="담당자 김하늘(010-1234-5678)에게 문의하세요.")
    assert outcome.status is RerunStatus.REGENERATED
    assert "010-1234-5678" not in outcome.result.answer and "김하늘" not in outcome.result.answer


def test_rerun_still_blocked_by_other_rule_keeps_claim():
    ports = FakePorts()
    outcome, _ = run(ports, semantic=False)
    assert outcome.status is RerunStatus.STILL_BLOCKED
    assert outcome.result.block.rule_id == "POST-SAFE-01" and outcome.result.event is not None
    assert ports.claimed == {"rpt-1"}  # 유료 재실행을 반복하지 않도록 점유 유지


# ---------- 승인되지 않은 요청 ----------


@pytest.mark.parametrize("status", ["ai_reviewing", "pending_instructor", "upheld", "approved"])
def test_unapproved_report_never_reruns(status):
    ports = FakePorts(ticket(report_status=status))
    outcome, llm = run(ports)
    assert outcome.status is RerunStatus.REFUSED and outcome.reason == "not_approved"
    assert llm.calls == [] and "claim" not in ports.log and "verify" not in ports.log


@pytest.mark.parametrize("rule_id, reason", [
    ("POST-EXAM-01", "mandatory_rule"), ("PRE-PII-01", "mandatory_rule"),
    ("PRE-INJ-01", "rule_not_exemptable"), ("POST-SAFE-01", "rule_not_exemptable"),
    ("LIM-TOKEN-01", "rule_not_exemptable"), ("NOPE-01", "unknown_rule"),
])
def test_non_exemptable_rules_never_rerun(rule_id, reason):
    ports = FakePorts(ticket(rule_id=rule_id, event_rule_id=rule_id))
    outcome, llm = run(ports)
    assert (outcome.status, outcome.reason) == (RerunStatus.REFUSED, reason)
    assert llm.calls == [] and "claim" not in ports.log


def test_missing_report_is_refused():
    ports = FakePorts(ticket(report_id="rpt-other"))
    outcome, llm = run(ports)
    assert outcome.reason == "report_not_found" and llm.calls == []


@pytest.mark.parametrize("changes", [
    {"regenerated_turn_id": "turn-x"}, {"exception_consumed_at": datetime(2026, 12, 22, tzinfo=UTC)},
])
def test_already_rerun_report_is_refused(changes):
    outcome, llm = run(FakePorts(ticket(**changes)))
    assert outcome.reason == "already_rerun" and llm.calls == []


# ---------- 서버 기준 재검증 ----------


def test_unverified_learner_is_refused():
    ports = FakePorts(verified=None)
    outcome, llm = run(ports)
    assert outcome.reason == "learner_not_verified" and llm.calls == [] and "claim" not in ports.log


@pytest.mark.parametrize("verified_ctx", [ctx(user="u-other"), ctx(course="other-course")])
def test_context_for_another_learner_or_course_is_refused(verified_ctx):
    outcome, llm = run(FakePorts(verified=VerifiedLearner(verified_ctx)))
    assert outcome.reason == "context_mismatch" and llm.calls == []


def test_no_rerun_while_any_exam_is_active():
    outcome, llm = run(FakePorts(verified=VerifiedLearner(ctx(exam=True))))
    assert outcome.reason == "exam_in_progress" and llm.calls == []


@pytest.mark.parametrize("state", [None, ExamState.IN_PROGRESS])
def test_exam_origin_waits_until_submission(state):
    ports = FakePorts(ticket(original_mode=Mode.EXAM), verified=VerifiedLearner(ctx(), state))
    outcome, llm = run(ports)
    assert outcome.reason == "exam_in_progress" and llm.calls == []


def test_exam_origin_after_submission_reruns():
    ports = FakePorts(ticket(original_mode=Mode.EXAM), verified=VerifiedLearner(ctx(), ExamState.SUBMITTED))
    outcome, _ = run(ports)
    assert outcome.status is RerunStatus.REGENERATED


# ---------- 중복 실행과 실패 ----------


def test_second_rerun_after_save_is_refused():
    ports = FakePorts()
    first, _ = run(ports)
    second, llm = run(ports)
    assert first.status is RerunStatus.REGENERATED and len(ports.saved) == 1
    assert second.reason == "already_rerun" and llm.calls == []


def test_concurrent_rerun_is_refused_by_claim():
    ports = FakePorts()
    ports.lease = "lease-other-worker"  # 다른 워커가 점유 중
    outcome, llm = run(ports)
    assert outcome.reason == "already_claimed" and llm.calls == []


def test_model_failure_releases_claim_for_retry():
    ports = FakePorts()
    outcome, _ = run(ports, llm=FakeLLM(error=TimeoutError("provider detail")))
    assert (outcome.status, outcome.reason) == (RerunStatus.UNAVAILABLE, "model_error")
    assert ports.claimed == set() and ports.log[-1] == "release"
    retry, _ = run(ports)
    assert retry.status is RerunStatus.REGENERATED


def test_unexpected_error_releases_claim_and_propagates():
    ports = FakePorts()
    _, deps_for, hooks_for = setup()

    def boom(request, deps):
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError):
        rerun_approved("rpt-1", ports=ports, deps_for=deps_for, hooks_for=hooks_for, run=boom)
    assert ports.claimed == set()


def test_plain_hooks_cannot_be_used_for_rerun():
    ports = FakePorts()
    llm, deps_for, _ = setup()

    def plain(context, exemption):
        return HarnessHooks(context, snapshot(), daily_usage=DailyUsage(0, 50_000), tool_policies=(SEARCH_TOOL_POLICY,))

    with pytest.raises(TypeError):
        rerun_approved("rpt-1", ports=ports, deps_for=deps_for, hooks_for=plain)
    assert llm.calls == [] and ports.claimed == set()



# ---------- STEP 2-3 안전성 보완 ----------


@pytest.mark.parametrize("changes, reason", [
    ({"event_rule_id": "POST-SAFE-01"}, "rule_mismatch"),
    ({"turn_user_id": "u-other"}, "learner_mismatch"),
    ({"event_user_id": "u-other"}, "learner_mismatch"),
    ({"event_outcome": "passed"}, "not_a_block"),
    ({"turn_status": "answered"}, "not_a_block"),
    ({"message": "  "}, "question_missing"),
])
def test_report_event_and_turn_must_link_to_the_same_block(changes, reason):
    ports = FakePorts(ticket(**changes))
    outcome, llm = run(ports)
    assert outcome.reason == reason and llm.calls == [] and "claim" not in ports.log


def test_retry_limit_stops_paid_reruns():
    ports = FakePorts(ticket(attempts=3))
    outcome, llm = run(ports)
    assert outcome.reason == "retry_limit" and llm.calls == []


def test_model_failures_are_retried_only_up_to_the_limit():
    ports = FakePorts()
    reasons = [run(ports, llm=FakeLLM(error=TimeoutError()))[0].reason for _ in range(4)]
    assert reasons == ["model_error", "model_error", "model_error", "retry_limit"]
    assert ports.lease is None and not ports.saved


def test_worker_crash_after_claim_leaves_nothing_saved_and_can_resume():
    ports = FakePorts()
    llm, deps_for, hooks_for = setup()

    def crash(request, deps):
        raise KeyboardInterrupt  # 워커 종료를 흉내 낸다

    with pytest.raises(KeyboardInterrupt):
        rerun_approved("rpt-1", ports=ports, deps_for=deps_for, hooks_for=hooks_for, run=crash)
    assert ports.lease is None and not ports.saved  # 운영에서는 트랜잭션 취소로 같은 결과
    retry, _ = run(ports)
    assert retry.status is RerunStatus.REGENERATED and len(ports.saved) == 1


def test_exam_started_during_rerun_discards_result():
    ports = FakePorts(verify_after=VerifiedLearner(ctx(exam=True)))
    outcome, llm = run(ports)
    assert outcome.reason == "exam_in_progress" and outcome.result is None
    assert len(llm.calls) == 1 and not ports.saved and ports.lease is None


def test_learner_unenrolled_during_rerun_discards_result():
    ports = FakePorts(verify_after=UNVERIFIED)
    outcome, _ = run(ports)
    assert outcome.reason == "learner_not_verified" and not ports.saved


def test_save_failure_after_model_success_releases_and_hides_answer():
    ports = FakePorts(save_error=RuntimeError("db down"))
    outcome, llm = run(ports)
    assert (outcome.status, outcome.reason, outcome.result) == (RerunStatus.UNAVAILABLE, "save_failed", None)
    assert len(llm.calls) == 1 and ports.lease is None
    ports.save_error = None
    retry, _ = run(ports)
    assert retry.status is RerunStatus.REGENERATED and len(ports.saved) == 1


def test_lost_lease_does_not_save_twice():
    ports = FakePorts()
    original_complete = ports.complete

    def other_worker_saved_first(lease, t, result):
        ports.saved.append("other")  # 다른 워커가 먼저 저장했다
        return original_complete(lease, t, result)

    ports.complete = other_worker_saved_first
    outcome, _ = run(ports)
    assert outcome.reason == "already_saved" and outcome.result is None and ports.saved == ["other"]


def test_rerun_hooks_reject_a_different_question_even_inside_the_runner():
    ports = FakePorts()
    _, deps_for, hooks_for = setup()

    def swap_question(request, deps):
        return run_tutor(TutorRequest("다른 질문으로 바꿔치기", request.ctx), deps)

    outcome = rerun_approved("rpt-1", ports=ports, deps_for=deps_for, hooks_for=hooks_for, run=swap_question)
    assert outcome.status is RerunStatus.STILL_BLOCKED
    assert outcome.result.block.source == "exemption" and outcome.result.event is None
    assert not outcome.exemption_applied


# ---------- 판단 불가 차단(이벤트 없음)은 저장하지 않는다 ----------


def test_usage_unknown_block_is_retried_not_saved():
    ports = FakePorts()
    llm = FakeLLM(HARMFUL, usage=(None, None))  # 공급자가 사용량을 주지 않음 → usage_unknown으로 멈춤(위반 아님)
    _, deps_for, hooks_for = setup(llm=llm)
    outcome = rerun_approved("rpt-1", ports=ports, deps_for=deps_for, hooks_for=hooks_for)
    assert (outcome.status, outcome.reason) == (RerunStatus.UNAVAILABLE, "guard_unavailable")
    assert ports.saved == [] and ports.lease is None  # 1회용 예외를 장애로 쓰지 않는다


def test_caller_reported_guard_failure_is_retried_not_saved():
    ports = FakePorts()
    _, deps_for, hooks_for = setup()
    outcome = rerun_approved("rpt-1", ports=ports, deps_for=deps_for, hooks_for=hooks_for,
                             unavailable=lambda result: "guard_unavailable")
    assert (outcome.status, outcome.reason) == (RerunStatus.UNAVAILABLE, "guard_unavailable") and ports.saved == []
