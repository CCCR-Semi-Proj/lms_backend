"""차단 신고의 1차 분류(H-6): 정상 차단(violation) / 오탐(false_positive) / 판정 보류(undecided)와 근거.

judge_report()는 DB를 쓰지 않는다. 모델 호출은 call(prompt, max_output_tokens)로 주입받는다(운영에서는
app.ai.llm_calls.call_model). 같은 함수를 평가(H-8)에도 쓴다. 최종 판단은 강사가 한다.

- 자료는 마스킹·경계 처리한 fact 목록으로만 보낸다(guard.build_facts). 신고 사유의 판정 지시는 내용을 뺀다.
- 응답은 스키마·근거 검증을 통과해야 쓴다(schemas.parse_classification). 실패하면 판정 보류다.
- 모델 미설정·공급자 오류·사용량 미확인·실행 제한은 모두 판정 보류이며, 오탐 확정이나 차단 해제로 이어지지 않는다.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from app.ai.fp_judge.guard import build_facts, protect_output
from app.ai.fp_judge.prompting import build_judge_prompt
from app.ai.fp_judge.schemas import (
    RETRYABLE_REASONS, Classification, Fact, JudgeInput, parse_classification, undecided,
)
from app.ai.llm_calls import BudgetRefused, CallResult, LLMCallError, ModelNotConfigured

MAX_OUTPUT_TOKENS = 800

ModelCall = Callable[[str, int], CallResult]


@dataclass(frozen=True)
class JudgeOutcome:
    classification: Classification
    facts: dict[str, Fact]
    reporter_reason_withheld: bool
    retryable: bool = False  # 작업을 다시 시도하면 나아질 수 있는 실패(공급자 오류, 형식 오류 등)
    call: CallResult | None = None  # 공급자가 응답한 호출. 사용량 기록은 호출자가 한다


def judge_report(
    report: JudgeInput,
    call: ModelCall | None,
    *,
    registered_names: Iterable[str] = (),
    injection_threshold: float = 0.8,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    step_allowed: bool = True,
) -> JudgeOutcome:
    names = tuple(registered_names)
    facts, withheld = build_facts(report, registered_names=names, injection_threshold=injection_threshold)

    def done(classification: Classification, *, retryable: bool = False, result: CallResult | None = None):
        return JudgeOutcome(protect_output(classification, names), facts, withheld, retryable, result)

    if not step_allowed:
        return done(undecided("limit"))
    if call is None:
        return done(undecided("model_unavailable"))
    try:
        result = call(build_judge_prompt(facts), max_output_tokens)
    except ModelNotConfigured:
        return done(undecided("model_unavailable"))
    except BudgetRefused as refused:
        return done(undecided("usage_unknown" if refused.cause == "usage_unknown" else "limit"))
    except LLMCallError:  # 공급자 오류. 원문은 남기지 않는다
        return done(undecided("model_error"), retryable=True)
    if not result.usage_known:
        return done(undecided("usage_unknown"), retryable=True, result=result)
    if not result.usable:
        return done(undecided("limit"), result=result)
    classification = parse_classification(result.reply.text, facts)
    return done(classification, retryable=classification.undecided_reason in RETRYABLE_REASONS, result=result)
