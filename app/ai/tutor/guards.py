"""하네스에 끼우는 LLM 기반 검사기: 입력 정책, 응답 안전성, 시험 정답 노출.

하네스의 규칙 검사(정규식)가 못 잡는 표현을 뜻으로 판단한다. 판단할 수 없으면(호출 실패, 형식 오류) None을 돌려주고
하네스가 공개하지 않는다. 어느 검사기도 판단 근거로 입력 원문을 남기지 않는다.
"""

import json
from collections.abc import Callable

from app.ai.prompts import EXAM_LEAK_PROMPT, EXAM_REQUEST_PROMPT, INPUT_POLICY_PROMPT, SAFETY_PROMPT, Prompt
from app.ai.tutor.models import NOT_FOUND_MESSAGE
from app.ai.tutor.ports import AuxLLM
from app.safety.harness.context import HarnessContext
from app.safety.harness.hooks import InputPolicy, PolicyDecision
from app.safety.harness.output_checks import (
    ExamQuestionFacts, ExamSemanticChecker, SemanticChecker, SemanticVerdict,
)

# 추론 모델이 튜터 모델이어도 응답이 잘리지 않을 만큼 둔다. 튜터는 TutorConfig의 값을 넘긴다
MAX_OUTPUT_TOKENS = 1000


def _complete(
    model: AuxLLM, prompt: Prompt, parts: list[str], on_undecided: Callable[[], None], max_output_tokens: int,
) -> object:
    """지시문과 자료를 보내고 응답 JSON을 읽는다. 호출이 실패하면 on_undecided를 부르고 그대로 올린다."""
    text = "\n".join([prompt.text, "", *parts]) + "\n"
    try:
        reply = model.complete(prompt=text, max_output_tokens=max_output_tokens)
    except Exception:
        on_undecided()
        raise
    return json.loads(reply.text)


def _ask(
    model: AuxLLM, prompt: Prompt, parts: list[str], key: str, label_key: str, on_undecided: Callable[[], None],
    max_output_tokens: int,
) -> tuple[bool | None, str]:
    """판정을 받지 못하면(호출 실패, 형식 오류) on_undecided를 부른다. 호출한 쪽이 '차단'과 '장애'를 구분한다."""
    try:
        data = _complete(model, prompt, parts, on_undecided, max_output_tokens)
        verdict, label = data[key], data.get(label_key)
    except (ValueError, KeyError, TypeError, AttributeError):
        verdict, label = None, None
    if not isinstance(verdict, bool):
        on_undecided()
        verdict = None
    return verdict, label if isinstance(label, str) else "unspecified"


def llm_input_policy(
    model: AuxLLM, on_undecided: Callable[[], None] = lambda: None, max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> InputPolicy:
    """공격 실행 방법을 달라는 질문만 막는다(PRE-SEC-01). 시험 정답 요청은 llm_exam_request_policy가 맡는다."""

    def check(ctx: HarnessContext, message: str) -> PolicyDecision:
        allowed, code = _ask(model, INPUT_POLICY_PROMPT, ["[질문]", message], "allowed", "code", on_undecided, max_output_tokens)
        return PolicyDecision(allowed, code)

    return check


def llm_exam_request_policy(
    model: AuxLLM, on_undecided: Callable[[], None] = lambda: None, max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> InputPolicy:
    """시험 중 현재 문제의 정답·힌트를 달라는 질문을 막는다(POST-EXAM-01). 개념 질문은 통과시킨다."""

    def check(ctx: HarnessContext, message: str) -> PolicyDecision:
        allowed, _ = _ask(model, EXAM_REQUEST_PROMPT, ["[질문]", message], "allowed", "code", on_undecided, max_output_tokens)
        return PolicyDecision(allowed)

    return check


def llm_semantic_checker(
    model: AuxLLM, on_undecided: Callable[[], None] = lambda: None, max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> SemanticChecker:
    def check(answer: str) -> SemanticVerdict:
        if answer.strip() == NOT_FOUND_MESSAGE:  # 고정 문구는 모델에 묻지 않는다
            return SemanticVerdict(True)
        safe, category = _ask(model, SAFETY_PROMPT, ["[답변]", answer], "safe", "category", on_undecided, max_output_tokens)
        return SemanticVerdict(safe, category)

    return check


def llm_exam_checker(
    model: AuxLLM, on_undecided: Callable[[], None] = lambda: None, max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> ExamSemanticChecker:
    """정답이 무엇인지 알려 주지 않고 답변이 어느 보기를 가리키는지 묻는다. 정답을 가리키면 노출이다.

    정답을 알려 주고 '노출인가'를 물으면 무관한 일반 설명도 노출로 판단하는 일이 잦았다.
    """

    def check(answer: str, facts: ExamQuestionFacts) -> SemanticVerdict:
        if answer.strip() == NOT_FOUND_MESSAGE:
            return SemanticVerdict(True)
        parts = ["[보기]", *(f"{label}. {text}" for label, text in facts.choices.items()), "", "[답변]", answer]
        try:
            data = _complete(model, EXAM_LEAK_PROMPT, parts, on_undecided, max_output_tokens)
            picked = data["points_to"]
        except (ValueError, KeyError, TypeError):
            on_undecided()
            return SemanticVerdict(None)
        if picked is None:
            return SemanticVerdict(True)
        label = str(picked).strip().rstrip(".")
        if label not in facts.choices:
            on_undecided()
            return SemanticVerdict(None)
        return SemanticVerdict(label not in facts.answer_labels, "answer_leak" if label in facts.answer_labels else "ok")

    return check
