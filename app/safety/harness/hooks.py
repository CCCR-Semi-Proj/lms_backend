"""요청 단위 공통 Harness Hook.

AI 실행 쪽은 요청마다 HarnessHooks를 하나 만들고 다음 순서로 호출한다.

    check_input → (before_step → [before_tool] → before_model → after_model | fail_model)* → check_output

- 차단되면 HarnessBlocked를 던진다. 그 뒤의 모든 호출도 같은 차단으로 HarnessBlocked를 던진다.
- 순서를 어기면(입력 검사 전 실행, 출력 검사 후 추가 실행) HookOrderError를 던지고 요청을 차단 상태로 만든다.
- 이미 발급된 모델 호출 permit의 정산(after_model, fail_model)은 차단 뒤에도 받는다.
- 예외 메시지와 이벤트 사유에는 원문, 도구 인자 값, 답변, 시험 정답을 넣지 않는다.
- 운영 경로에서는 의미 기반 검사를 생략할 수 없다. 1회용 예외도 이 클래스로는 받지 않는다(HITL·DB 연동 후 추가).
"""

import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from app.safety.harness import input_checks, output_checks
from app.safety.harness.context import CheckResult, Feature, HarnessContext
from app.safety.harness.limits import ModelCallPermit, RequestLimits, check_daily_usage
from app.safety.harness.output_checks import ExamQuestionFacts, ExamSemanticChecker, SemanticChecker
from app.safety.harness.rules import RuleId, RuleSnapshot

# ---------- 차단과 이벤트 ----------


@dataclass(frozen=True)
class HookBlock:
    """요청을 멈춘 첫 사유. rule이 없으면 하네스 규칙이 아닌 차단(도구 권한, 호출 순서, 검사 오류)이다."""

    source: str
    reason: str
    result: CheckResult | None = None

    @property
    def rule_id(self) -> str | None:
        return self.result.rule_id if self.result else None


class HarnessBlocked(Exception):
    """요청이 차단됨. 메시지는 안전한 사유만 담는다."""

    def __init__(self, block: HookBlock) -> None:
        super().__init__(block.reason)
        self.block = block


class HookOrderError(HarnessBlocked):
    """Hook 호출 순서 위반. 요청을 차단 상태로 만든다."""


@dataclass(frozen=True)
class HarnessEvent:
    """HARNESS_EVENTS 한 행 후보. 저장은 하지 않는다. turn_id는 백엔드가 저장 시점에 채운다."""

    event_id: str
    feature: str
    user_id: str
    thread_id: str | None
    rule_id: str
    rule_version: int
    outcome: str
    reason: str | None
    created_at: datetime
    request_id: str
    trace_id: str
    exam_session_id: str | None = None  # 관측용. harness_events에는 컬럼이 없다


# ---------- 입력 정책, 일일 사용량, 도구 정책 ----------


@dataclass(frozen=True)
class PolicyDecision:
    """시험·보안 입력 정책 판단. allowed=None은 판단 불가. code는 영문 소문자 분류명."""

    allowed: bool | None
    code: str = "unspecified"


InputPolicy = Callable[[HarnessContext, str], PolicyDecision]
"""시험·보안 입력 정책(세부 기준 미확정). 마스킹된 질문을 받는다."""


@dataclass(frozen=True)
class DailyUsage:
    """백엔드가 집계한 학습자 오늘 사용량과 상한. 모르면 None."""

    used_tokens_today: int | None
    daily_limit: int | None


@dataclass(frozen=True)
class ToolPolicy:
    """등록된 MCP 도구 하나의 허용 정책. 내부·외부 MCP 모두 같은 검사를 받는다.

    course_arg, unit_arg: 범위를 나타내는 인자 이름. 값은 서버 컨텍스트로 검증하고 채운다.
    """

    name: str
    features: frozenset[Feature]
    allowed_args: frozenset[str]
    course_arg: str | None = None
    unit_arg: str | None = None
    allowed_in_exam: bool = False
    external: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("tool name must be a non-empty string")
        object.__setattr__(self, "features", frozenset(Feature(f) for f in self.features))
        object.__setattr__(self, "allowed_args", frozenset(self.allowed_args))
        for arg in (self.course_arg, self.unit_arg):
            if arg is not None and arg not in self.allowed_args:
                raise ValueError("scope argument must be in allowed_args")


# ---------- Hook ----------


class _State(StrEnum):
    NEW = "new"
    RUNNING = "running"
    FINISHED = "finished"


def _new_event_id() -> str:
    """API 명세의 HARNESS_EVENTS ID 형식(evt-…). 이벤트마다 새로 만들어 다른 요청과 겹치지 않는다."""
    return f"evt-{uuid.uuid4().hex}"


class HarnessHooks:
    """요청 하나의 하네스 상태. 요청마다 새로 만들고 다른 요청과 공유하지 않는다.

    동시성: 한 이벤트 루프 안의 asyncio 동시 호출만 고려했다. 스레드 간 공유는 검증하지 않았다.
    """

    def __init__(
        self,
        ctx: HarnessContext,
        snapshot: RuleSnapshot,
        *,
        daily_usage: DailyUsage,
        tool_policies: Iterable[ToolPolicy],
        semantic_checker: SemanticChecker | None,
        exam_semantic_checker: ExamSemanticChecker | None = None,
        exam_question: ExamQuestionFacts | None = None,
        registered_names: Iterable[str] = (),
        input_policy: InputPolicy | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        new_id: Callable[[], str] = _new_event_id,
    ) -> None:
        if not isinstance(ctx, HarnessContext) or not isinstance(snapshot, RuleSnapshot):
            raise TypeError("HarnessHooks needs HarnessContext and RuleSnapshot")
        if not isinstance(daily_usage, DailyUsage):
            raise TypeError("daily_usage must be DailyUsage")
        if not ctx.is_exam and exam_question is not None:
            raise ValueError("exam question given outside exam mode")
        self.ctx = ctx
        self.snapshot = snapshot
        self.limits = RequestLimits(ctx, snapshot)
        self._daily = daily_usage
        self._tools: dict[str, ToolPolicy] = {}
        for policy in tool_policies:
            if not isinstance(policy, ToolPolicy) or policy.name in self._tools:
                raise ValueError("tool_policies must be unique ToolPolicy entries")
            self._tools[policy.name] = policy
        self._semantic = semantic_checker
        self._exam_semantic = exam_semantic_checker
        self._exam_question = exam_question
        self._names = tuple(registered_names)
        self._input_policy = input_policy
        self._clock = clock
        self._new_id = new_id
        self._state = _State.NEW
        self.results: list[CheckResult] = []
        self.block: HookBlock | None = None
        self.event: HarnessEvent | None = None
        self.safe_message: str | None = None
        self.input_policy_applied = False
        self.tool_calls = 0

    # ----- 상태 -----

    @property
    def may_proceed(self) -> bool:
        return self.block is None and self._state is _State.RUNNING

    def _stop(self, block: HookBlock, error: type[HarnessBlocked] = HarnessBlocked) -> HarnessBlocked:
        """첫 차단만 기록하고 이벤트를 한 번만 만든다. 던질 예외를 돌려준다."""
        if self.block is None:
            self.block = block
            if block.result is not None:
                r = block.result
                self.event = HarnessEvent(
                    event_id=self._new_id(), feature=self.ctx.feature.value, user_id=self.ctx.user_id,
                    thread_id=self.ctx.thread_id, rule_id=r.rule_id.value, rule_version=r.rule_version,
                    outcome=r.outcome.value, reason=r.reason, created_at=self._clock(),
                    request_id=self.ctx.request_id, trace_id=self.ctx.trace_id, exam_session_id=self.ctx.exam_session_id,
                )
        return error(self.block)

    def _from_result(self, source: str, result: CheckResult) -> HarnessBlocked:
        return self._stop(HookBlock(source, result.reason or "차단", result))

    def _require_running(self, step: str) -> None:
        if self.block is not None:
            raise HarnessBlocked(self.block)
        if self._state is _State.NEW:
            raise self._stop(HookBlock("order", f"입력 검사 전에 {step} 호출"), HookOrderError)
        if self._state is _State.FINISHED:
            raise self._stop(HookBlock("order", f"출력 검사 후에 {step} 호출"), HookOrderError)

    # ----- 입력 -----

    def check_input(self, message: str) -> str:
        """PII 마스킹 → 인젝션 → 시험·보안 입력 정책 → 일일 사용량. 통과하면 AI에 넘길 safe_message를 돌려준다."""
        if self.block is not None:
            raise HarnessBlocked(self.block)
        if self._state is not _State.NEW:
            raise self._stop(HookBlock("order", "입력 검사를 두 번 호출"), HookOrderError)
        try:
            checked = input_checks.check_input(self.ctx, self.snapshot, message, self._names)
        except TypeError:
            raise self._stop(HookBlock("input", "입력 형식 오류")) from None
        self.results.extend(checked.results)
        self.safe_message = output_checks.mask_secrets(checked.safe_message)[0]
        if checked.blocked_by:
            raise self._from_result("input", checked.blocked_by)
        safe_message = self.safe_message

        if self._input_policy is not None:
            try:
                decision = self._input_policy(self.ctx, safe_message)
            except Exception:
                decision = None
            if not isinstance(decision, PolicyDecision) or decision.allowed is None:
                raise self._stop(HookBlock("input_policy", "시험·보안 입력 정책 판단 불가"))
            self.input_policy_applied = True
            if not decision.allowed:
                code = decision.code if isinstance(decision.code, str) and decision.code.isascii() and decision.code.replace("_", "").isalnum() else "unspecified"
                raise self._stop(HookBlock("input_policy", f"시험·보안 입력 정책 위반 (분류: {code})"))

        token_rule = self.snapshot.get(RuleId.LIM_TOKEN_01)
        requested = token_rule.threshold_value if token_rule.enabled else 0
        try:
            daily = check_daily_usage(self.snapshot, self._daily.used_tokens_today, self._daily.daily_limit, requested)
        except ValueError:
            raise self._stop(HookBlock("input", "일일 사용량 값 오류")) from None
        self.results.append(daily)
        if daily.blocked:
            raise self._from_result("input", daily)

        self._state = _State.RUNNING
        return safe_message

    # ----- 실행 -----

    def before_step(self) -> None:
        """그래프 노드 실행 직전. 단계 상한을 넘으면 차단."""
        self._require_running("before_step")
        result = self.limits.before_step()
        if result.blocked:
            raise self._from_result("limit", result)

    def before_tool(self, name: str, args: Mapping[str, object]) -> dict[str, object]:
        """MCP 도구 호출 직전. 검증·범위 고정한 인자를 돌려준다. 이 값으로만 도구를 호출한다."""
        self._require_running("before_tool")
        policy = self._tools.get(name) if isinstance(name, str) else None
        if policy is None:
            raise self._stop(HookBlock("tool", "등록되지 않은 도구"))
        label = f"도구 {policy.name}"
        if self.ctx.feature not in policy.features:
            raise self._stop(HookBlock("tool", f"{label}: 이 기능에서 허용되지 않음"))
        if self.ctx.is_exam and not policy.allowed_in_exam:
            raise self._stop(HookBlock("tool", f"{label}: 시험 중 사용할 수 없음"))
        if not isinstance(args, Mapping) or not all(isinstance(k, str) for k in args):
            raise self._stop(HookBlock("tool", f"{label}: 인자 형식 오류"))
        unknown = set(args) - policy.allowed_args
        if unknown:
            raise self._stop(HookBlock("tool", f"{label}: 허용되지 않은 인자 {len(unknown)}개"))
        checked = dict(args)
        if policy.course_arg:
            if policy.course_arg in args and args[policy.course_arg] != self.ctx.course_id:
                raise self._stop(HookBlock("tool", f"{label}: 수강 과목 범위 밖"))
            checked[policy.course_arg] = self.ctx.course_id
        if policy.unit_arg:
            allowed = self.ctx.allowed_unit_ids
            given = args.get(policy.unit_arg)
            if given is None:
                if not allowed:
                    raise self._stop(HookBlock("tool", f"{label}: 검색 가능한 단원 없음"))
                checked[policy.unit_arg] = sorted(allowed)
            else:
                units = [given] if isinstance(given, str) else given
                if not isinstance(units, (list, tuple)) or not units or not all(isinstance(u, str) for u in units):
                    raise self._stop(HookBlock("tool", f"{label}: 단원 인자 형식 오류"))
                if not set(units) <= allowed:
                    raise self._stop(HookBlock("tool", f"{label}: 허용 단원 범위 밖"))
                checked[policy.unit_arg] = list(units)
        self.tool_calls += 1
        return checked

    def before_model(self, estimated_input_tokens: int, max_output_tokens: int) -> ModelCallPermit:
        """모델 호출 직전. 예산 안이면 permit을 돌려준다. 호출 후 반드시 after_model 또는 fail_model로 정산한다."""
        self._require_running("before_model")
        try:
            result, permit = self.limits.before_model(estimated_input_tokens, max_output_tokens)
        except ValueError:
            raise self._stop(HookBlock("limit", "토큰 예상치 값 오류")) from None
        if permit is None:
            raise self._from_result("limit", result)
        return permit

    def after_model(self, permit: ModelCallPermit, input_tokens: int | None, output_tokens: int | None) -> None:
        """실제 사용량 정산. 차단 뒤에도 기존 permit 정산은 받는다. 정산 후 차단 상태면 HarnessBlocked."""
        try:
            result = self.limits.after_model(permit, input_tokens, output_tokens)
        except ValueError:
            raise self._stop(HookBlock("limit", "모델 사용량 값 오류 또는 알 수 없는 호출")) from None
        if result.blocked:
            raise self._from_result("limit", result)
        if self.block is not None:
            raise HarnessBlocked(self.block)

    def fail_model(self, permit: ModelCallPermit, input_tokens: int | None = None, output_tokens: int | None = None) -> None:
        """모델 호출 실패·취소. except/finally에서 호출한다. 예외를 던지지 않고 상태만 기록한다(원래 예외를 가리지 않도록)."""
        try:
            result = self.limits.fail_model(permit, input_tokens, output_tokens)
        except ValueError:
            self._stop(HookBlock("limit", "모델 사용량 값 오류 또는 알 수 없는 호출"))
            return
        if result.blocked:
            self._from_result("limit", result)

    # ----- 출력 -----

    def check_output(self, answer: str) -> str:
        """최종 출력 검사. 통과하면 공개할 public_answer를 돌려준다. 이후 이 요청의 실행은 모두 거부된다."""
        self._require_running("check_output")
        self._state = _State.FINISHED
        if self.limits.open_calls:
            raise self._stop(HookBlock("output", "정산되지 않은 모델 호출이 있어 공개할 수 없음"))
        try:
            out = output_checks.check_output(
                self.ctx, self.snapshot, answer,
                exam_question=self._exam_question,
                prior_results=self.results + ([self.limits.blocked_by] if self.limits.blocked_by else []),
                registered_names=self._names,
                semantic_checker=self._semantic,
                exam_semantic_checker=self._exam_semantic,
                require_semantic_check=True,
            )
        except Exception as exc:
            raise self._stop(HookBlock("output", f"출력 검사 오류 ({type(exc).__name__})")) from None
        self.results.extend(out.results)
        if not out.may_publish:
            blocked = out.blocked_by
            if blocked is not None:
                raise self._from_result("output", blocked)
            raise self._stop(HookBlock("output", "공개 가능한 답변 없음"))
        return out.public_answer
