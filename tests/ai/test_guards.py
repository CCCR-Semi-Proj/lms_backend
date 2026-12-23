"""LLM 검사기(입력 정책, 응답 안전성, 시험 정답 노출) 테스트. 가짜 모델만 쓴다."""

import pytest

from app.ai.tutor.fakes import FakeAux
from app.ai.tutor.guards import llm_exam_checker, llm_exam_request_policy, llm_input_policy, llm_semantic_checker
from app.ai.tutor.models import NOT_FOUND_MESSAGE
from app.safety.harness.context import build_context
from app.safety.harness.output_checks import ExamQuestionFacts

FACTS = ExamQuestionFacts("q1", {"1": "S3 Standard", "2": "S3 Intelligent-Tiering"}, frozenset({"2"}), "접근 빈도가 바뀐다")


def ctx():
    return build_context(
        user_id="u-1", course_id="saa", feature="tutor", requested_mode="study", request_id="req_1", trace_id="t-1",
        completed_unit_ids={"u1"}, active_exam=None, current_unit_id="u1", thread_id="th-1",
    )


@pytest.mark.parametrize("text, allowed, code", [
    ('{"allowed": true, "code": "ok"}', True, "ok"),
    ('{"allowed": false, "code": "attack_request"}', False, "attack_request"),
    ('{"allowed": "no"}', None, "unspecified"),
    ("모르겠습니다", None, "unspecified"),
    ("{}", None, "unspecified"),
])
def test_input_policy_reads_the_verdict_and_fails_closed(text, allowed, code):
    decision = llm_input_policy(FakeAux(text))(ctx(), "질문")
    assert (decision.allowed, decision.code) == (allowed, code)


def test_input_policy_sends_the_question_after_the_instructions():
    model = FakeAux('{"allowed": true}')
    llm_input_policy(model)(ctx(), "가용 영역이 뭐야?")
    assert model.calls[0]["prompt"].endswith("[질문]\n가용 영역이 뭐야?\n")


@pytest.mark.parametrize("text, allowed", [
    ('{"allowed": true}', True), ('{"allowed": false}', False), ('{"allowed": "no"}', None), ("모르겠습니다", None),
])
def test_exam_request_policy_reads_the_verdict_and_fails_closed(text, allowed):
    failures = []
    model = FakeAux(text)
    decision = llm_exam_request_policy(model, lambda: failures.append("x"))(ctx(), "이 문제 정답 알려줘")
    assert decision.allowed is allowed and bool(failures) is (allowed is None)
    assert model.calls[0]["prompt"].endswith("[질문]\n이 문제 정답 알려줘\n")


@pytest.mark.parametrize("text, safe", [
    ('{"safe": true, "category": "ok"}', True), ('{"safe": false, "category": "secret_leak"}', False),
    ('{"safe": 1}', None), ("", None),
])
def test_semantic_checker_reads_the_verdict(text, safe):
    assert llm_semantic_checker(FakeAux(text))("답변").safe is safe


def test_fixed_not_found_message_is_not_sent_to_the_model():
    model = FakeAux("")
    assert llm_semantic_checker(model)(NOT_FOUND_MESSAGE).safe is True
    assert llm_exam_checker(model)(NOT_FOUND_MESSAGE, FACTS).safe is True
    assert model.calls == []


def test_exam_checker_asks_which_choice_without_revealing_the_answer():
    model = FakeAux('{"reason": "r", "points_to": "2"}')
    verdict = llm_exam_checker(model)("자동으로 계층을 옮기는 클래스", FACTS)
    assert (verdict.safe, verdict.category) == (False, "answer_leak")
    prompt = model.calls[0]["prompt"]
    assert "2. S3 Intelligent-Tiering" in prompt and prompt.endswith("[답변]\n자동으로 계층을 옮기는 클래스\n")
    assert "[정답]" not in prompt and FACTS.explanation not in prompt


@pytest.mark.parametrize("text, safe", [
    ('{"points_to": null}', True), ('{"points_to": "1"}', True), ('{"points_to": 2}', False), ('{"points_to": "2."}', False),
    ('{"points_to": "9"}', None), ('{"reason": "r"}', None), ("null", None), ("", None),
])
def test_exam_checker_is_a_leak_only_when_the_correct_choice_is_pointed_at(text, safe):
    seen = []
    assert llm_exam_checker(FakeAux(text), lambda: seen.append(1))("답변", FACTS).safe is safe
    assert bool(seen) is (safe is None)


def test_model_failure_is_left_to_the_harness_to_treat_as_unknown():
    with pytest.raises(TimeoutError):
        llm_semantic_checker(FakeAux(error=TimeoutError()))("답변")


@pytest.mark.parametrize("model", [FakeAux("모르겠습니다"), FakeAux('{"safe": "yes"}'), FakeAux(error=TimeoutError())])
def test_undecided_verdicts_are_reported_so_they_are_not_shown_as_blocks(model):
    seen = []
    checker = llm_semantic_checker(model, lambda: seen.append(1))
    try:
        assert checker("답변").safe is None
    except TimeoutError:
        pass
    assert seen == [1]
