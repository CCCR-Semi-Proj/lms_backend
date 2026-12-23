"""실행 제한: LIM-STEP-01(그래프 단계), LIM-TOKEN-01(요청 토큰), LIM-USER-01(학습자 일일 사용량).

RequestLimits는 요청 하나에 하나씩 만든다. 상한은 RuleSnapshot에서 읽고 코드에 고정하지 않는다.
규칙이 꺼져 있어도 실행 단계와 토큰 사용량은 계속 기록한다.
한 번 차단되면 이후 단계와 모델 호출은 모두 같은 차단 결과를 돌려받는다.

동시성: 메서드 안에 await가 없어서 한 이벤트 루프 안의 asyncio 동시 호출에서는 예약·정산이 섞이지 않는다.
여러 스레드나 여러 프로세스(파드)에서 같은 객체를 쓰는 경우는 검증하지 않았고 지원하지 않는다.
"""

from dataclasses import dataclass, field, replace
from itertools import count

from app.safety.harness.context import CheckResult, HarnessContext, Outcome
from app.safety.harness.rules import RuleId, RuleSnapshot


def _tokens(name: str, value: object, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class ModelCallPermit:
    """before_model이 허용한 호출 한 건. after_model에 그대로 넘긴다."""

    call_no: int
    reserved_tokens: int
    owner: object = field(repr=False, compare=False)


@dataclass(frozen=True)
class CallUsage:
    """모델 호출 한 건의 예약과 정산 결과. status: open(정산 전) | settled | failed. 사용량 None은 미확인."""

    call_no: int
    purpose: str
    reserved: int
    status: str = "open"
    input_tokens: int | None = None
    output_tokens: int | None = None


class RequestLimits:
    """요청 하나의 실행 단계와 토큰 사용량.

    - before_step(): 그래프 노드 실행 직전에 호출. 상한을 넘는 다음 단계를 막는다.
    - before_model(): 모델 호출 직전에 호출. 확정 사용량 + 진행 중 예약 + 이번 예상치가 상한을 넘으면 막는다.
    - after_model(): 모델 응답 후 LiteLLM의 실제 사용량으로 확정한다. 예약분은 이때 해제한다.
    - fail_model(): 호출 실패·취소·예외 시 except/finally에서 호출한다. 예약분을 해제한다.
    허용된 permit은 반드시 둘 중 하나로 정산한다. open_calls가 0이 아니면 답변을 공개하지 않는다.
    """

    def __init__(self, ctx: HarnessContext, snapshot: RuleSnapshot) -> None:
        if not isinstance(ctx, HarnessContext) or not isinstance(snapshot, RuleSnapshot):
            raise TypeError("RequestLimits needs HarnessContext and RuleSnapshot")
        self.request_id = ctx.request_id
        self._snapshot = snapshot
        self.steps = 0
        self.llm_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_known = True
        self._reserved: dict[int, int] = {}
        self._call_numbers = count(1)
        self.blocked_by: CheckResult | None = None
        # 첫 차단의 원인. "limit_exceeded"(규칙 위반) 또는 "usage_unknown"(사용량 확인 실패, 규칙 위반이 아님)
        self.block_cause: str | None = None
        self._calls: dict[int, CallUsage] = {}

    @property
    def calls(self) -> tuple["CallUsage", ...]:
        """호출별 예약·사용량 기록(측정용). 원문은 담지 않는다."""
        return tuple(self._calls.values())

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def open_calls(self) -> int:
        """정산되지 않은 모델 호출 수."""
        return len(self._reserved)

    @property
    def may_proceed(self) -> bool:
        return self.blocked_by is None

    def before_step(self) -> CheckResult:
        """LIM-STEP-01. 다음 단계가 상한 이하면 단계 수를 올리고 통과한다."""
        rule = self._snapshot.get(RuleId.LIM_STEP_01)
        if self.blocked_by:
            return self.blocked_by
        if rule.enabled and self.steps + 1 > rule.threshold_value:
            return self._block(rule, f"실행 단계 상한 초과 (다음 단계 {self.steps + 1} > 상한 {rule.threshold_value})")
        self.steps += 1
        return self._pass(rule)

    def before_model(
        self, estimated_input_tokens: int, max_output_tokens: int, *, purpose: str = "model",
    ) -> tuple[CheckResult, ModelCallPermit | None]:
        """LIM-TOKEN-01 호출 전 검사. 통과하면 permit을 돌려주고 예상치를 예약한다.

        예약분은 total_tokens에 더하지 않는다. 확정 사용량은 after_model에서만 더한다.
        """
        rule = self._snapshot.get(RuleId.LIM_TOKEN_01)
        need = _tokens("estimated_input_tokens", estimated_input_tokens) + _tokens("max_output_tokens", max_output_tokens, 1)
        if self.blocked_by:
            return self.blocked_by, None
        if not self.usage_known:
            return self._block(rule, "이전 모델 호출의 사용량을 확인할 수 없어 추가 호출을 막음", "usage_unknown"), None
        planned = self.total_tokens + sum(self._reserved.values()) + need
        if rule.enabled and planned > rule.threshold_value:
            reason = f"요청 토큰 예산 부족 (사용 {self.total_tokens} + 예약 {sum(self._reserved.values())} + 예상 {need} > 상한 {rule.threshold_value})"
            return self._block(rule, reason), None
        call_no = next(self._call_numbers)
        self._reserved[call_no] = need
        self._calls[call_no] = CallUsage(call_no, str(purpose), need)
        self.llm_calls += 1
        return self._pass(rule), ModelCallPermit(call_no, need, self)

    def after_model(self, permit: ModelCallPermit, input_tokens: int | None, output_tokens: int | None) -> CheckResult:
        """LIM-TOKEN-01 호출 후 검사. 실제 사용량을 누적하고 상한을 넘으면 이 응답을 쓰지 않게 차단한다.

        사용량을 모르면(None) 0으로 보지 않고 이후 호출과 이 응답을 막는다. 재시도도 각각 permit을 받아 누적한다.
        """
        return self._settle(permit, input_tokens, output_tokens, "모델 사용량을 확인할 수 없음")

    def fail_model(self, permit: ModelCallPermit, input_tokens: int | None = None, output_tokens: int | None = None) -> CheckResult:
        """호출 실패·취소·예외 처리. 예약분을 해제한다.

        실패 응답에 실제 사용량이 있으면 누적하고 상한을 검사한다. 실패한 호출에는 공개할 응답이 없다.
        사용량을 모르면 0으로 확정하지 않는다. 사용량 미확인 상태가 되어 이후 모델 호출을 막는다.
        """
        return self._settle(permit, input_tokens, output_tokens, "실패한 모델 호출의 사용량을 확인할 수 없음")

    def _settle(self, permit: ModelCallPermit, input_tokens: int | None, output_tokens: int | None, unknown_reason: str) -> CheckResult:
        rule = self._snapshot.get(RuleId.LIM_TOKEN_01)
        if not isinstance(permit, ModelCallPermit) or permit.owner is not self or permit.call_no not in self._reserved:
            raise ValueError("unknown or already settled model call")
        # 값 검증을 먼저 끝내야 잘못된 값으로 예약이 해제되지 않는다
        used_in = None if input_tokens is None else _tokens("input_tokens", input_tokens)
        used_out = None if output_tokens is None else _tokens("output_tokens", output_tokens)
        del self._reserved[permit.call_no]
        failed = unknown_reason.startswith("실패한")
        self._calls[permit.call_no] = replace(
            self._calls[permit.call_no], status="failed" if failed else "settled",
            input_tokens=used_in, output_tokens=used_out,
        )
        # 확인된 쪽은 보존한다. 하나라도 모르면 total_tokens는 하한값이 되고 추가 실행을 막는다.
        self.input_tokens += used_in or 0
        self.output_tokens += used_out or 0
        if used_in is None or used_out is None:
            self.usage_known = False
            return self._block(rule, unknown_reason, "usage_unknown")
        if self.blocked_by:
            return self.blocked_by
        if rule.enabled and self.total_tokens > rule.threshold_value:
            return self._block(rule, f"요청 토큰 상한 초과 (실제 {self.total_tokens} > 상한 {rule.threshold_value})")
        return self._pass(rule)

    def _pass(self, rule) -> CheckResult:
        return CheckResult(rule.rule_id, rule.version, rule.stage, Outcome.PASSED)

    def _block(self, rule, reason: str, cause: str = "limit_exceeded") -> CheckResult:
        # 첫 차단 사유를 유지한다
        if self.blocked_by is None:
            self.blocked_by = CheckResult(rule.rule_id, rule.version, rule.stage, Outcome.BLOCKED, reason=reason)
            self.block_cause = cause
        return self.blocked_by


def check_daily_usage(
    snapshot: RuleSnapshot,
    used_tokens_today: int | None,
    daily_limit: int | None,
    requested_tokens: int = 0,
) -> CheckResult:
    """LIM-USER-01. 백엔드가 집계한 오늘 사용량과 MODEL_CONFIGS 상한으로 판단한다.

    사용량이나 상한을 모르면 막는다. 이미 상한에 도달했거나 이번 요청 예상치를 더해 넘으면 막는다.
    동시 요청의 원자적 예약·집계는 이 함수가 하지 않는다.
    """
    rule = snapshot.get(RuleId.LIM_USER_01)
    requested = _tokens("requested_tokens", requested_tokens)
    if not rule.enabled:
        return CheckResult(rule.rule_id, rule.version, rule.stage, Outcome.PASSED, reason="규칙 비활성화")
    if used_tokens_today is None or daily_limit is None:
        return CheckResult(rule.rule_id, rule.version, rule.stage, Outcome.BLOCKED, reason="일일 사용량 또는 상한을 확인할 수 없음")
    used = _tokens("used_tokens_today", used_tokens_today)
    limit = _tokens("daily_limit", daily_limit)
    if used >= limit or used + requested > limit:
        return CheckResult(rule.rule_id, rule.version, rule.stage, Outcome.BLOCKED, reason=f"일일 사용량 상한 도달 (사용 {used} + 예상 {requested}, 상한 {limit})")
    return CheckResult(rule.rule_id, rule.version, rule.stage, Outcome.PASSED)
