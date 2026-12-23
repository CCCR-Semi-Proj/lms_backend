"""STEP 2-3: 검사기 준비 상태 판별. 빠진 검사기가 있으면 실행 전에 '사용 불가'로 끝낼 근거가 된다."""

from datetime import UTC, datetime

import pytest

from app.ai.tutor.models import NOT_FOUND_MESSAGE
from app.ai.tutor.nodes import SEARCH_TOOL_POLICY
from app.safety.harness.context import ActiveExam, build_context
from app.safety.harness.hooks import DailyUsage, HarnessBlocked, HarnessHooks, PolicyDecision, missing_checkers
from app.safety.harness.output_checks import ExamQuestionFacts, SemanticVerdict
from app.safety.harness.rules import INITIAL_RULE_VERSIONS, RuleSnapshot

POLICY = lambda ctx, text: PolicyDecision(True)  # noqa: E731
SAFE = lambda text: SemanticVerdict(True)  # noqa: E731
EXAM_SAFE = lambda text, facts: SemanticVerdict(True)  # noqa: E731
FACTS = ExamQuestionFacts("eq-1", {"A": "Amazon EBS", "B": "S3"}, frozenset({"B"}))


def ctx(exam=False):
    return build_context(
        user_id="u-1", course_id="saa", feature="tutor", requested_mode="exam" if exam else "study",
        request_id="req_1", trace_id="t-1", completed_unit_ids={"saa-u1"},
        active_exam=ActiveExam("es-1", "eq-1") if exam else None, current_unit_id=None if exam else "saa-u1",
        thread_id="th-1",
    )


def test_study_ready_and_missing():
    assert missing_checkers(ctx(), input_policy=POLICY, semantic_checker=SAFE) == ()
    assert missing_checkers(ctx(), input_policy=None, semantic_checker=None) == ("input_policy", "safety")
    assert missing_checkers(ctx(), input_policy=None, semantic_checker=SAFE, require_input_policy=False) == ()


def test_exam_needs_exam_checker_and_question():
    assert missing_checkers(ctx(True), input_policy=POLICY, semantic_checker=SAFE) == ("exam_request", "exam", "exam_question")
    assert missing_checkers(
        ctx(True), input_policy=POLICY, semantic_checker=SAFE, exam_semantic_checker=EXAM_SAFE, exam_question=FACTS,
        exam_request_policy=POLICY,
    ) == ()


@pytest.mark.parametrize("exam, rule", [(False, "POST-SAFE-01"), (True, "POST-EXAM-01")])
def test_not_found_path_without_checkers_is_what_the_readiness_check_prevents(exam, rule):
    """현재 main의 잘못된 차단 이벤트를 재현한다. 하네스는 계속 막아야 하고(우회 금지), 라우터가 실행 전에 걸러야 한다."""
    context = ctx(exam)
    assert missing_checkers(context, input_policy=None, semantic_checker=None)
    h = HarnessHooks(
        context, RuleSnapshot({v.rule_id: v for v in INITIAL_RULE_VERSIONS}), daily_usage=DailyUsage(0, 50_000),
        tool_policies=(SEARCH_TOOL_POLICY,), semantic_checker=None, exam_question=FACTS if exam else None, exam_request_policy=POLICY,
        clock=lambda: datetime(2026, 12, 22, tzinfo=UTC),
    )
    h.check_input("질문")
    h.before_step()
    with pytest.raises(HarnessBlocked) as err:
        h.check_output(NOT_FOUND_MESSAGE)  # 근거 없음 고정 문구도 검사기 없이는 공개하지 않는다
    assert err.value.block.rule_id == rule and h.event is not None
