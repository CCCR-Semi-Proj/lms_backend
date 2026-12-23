"""요청 단위 공통 Harness Hook.

AI 실행 쪽은 요청마다 HarnessHooks를 하나 만들고 다음 순서로 호출한다.

    check_input → (before_step → [before_tool] → before_model → after_model | fail_model)* → check_output

- 차단되면 HarnessBlocked를 던진다. 그 뒤의 모든 호출도 같은 차단으로 HarnessBlocked를 던진다.
- 순서를 어기면(입력 검사 전 실행, 출력 검사 후 추가 실행) HookOrderError를 던지고 요청을 차단 상태로 만든다.
- 이미 발급된 모델 호출 permit의 정산(after_model, fail_model)은 차단 뒤에도 받는다.
- 예외 메시지와 이벤트 사유에는 원문, 도구 인자 값, 답변, 시험 정답을 넣지 않는다.
- 운영 경로에서는 의미 기반 검사를 생략할 수 없다.
- HarnessHooks는 1회용 예외를 받지 않는다. 강사가 오탐으로 확정한 재실행만 ApprovedRerunHooks로 예외를 넘긴다.
  필수 규칙은 넣을 수 없고, 예외 가능 범위는 output_checks와 같다(현재 POST-SEC-02). 예외 소비 기록은 호출한 쪽이 한다.
- 입력 정책·출력 검사기가 모델을 부르면 before_guard_model / after_guard_model / fail_guard_model로
  같은 요청의 LIM-TOKEN-01 예산을 쓴다. 검사 단계(check_input, check_output, citation_check) 안에서만 부를 수 있다.
"""

import hashlib
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

from app.safety.harness import input_checks, output_checks
from app.safety.harness.context import CheckResult, Feature, HarnessContext, Outcome
from app.safety.harness.limits import ModelCallPermit, RequestLimits, check_daily_usage
from app.safety.harness.output_checks import (
    ExamQuestionFacts,
    ExamSemanticChecker,
    SemanticChecker,
    _exemptions,
)
from app.safety.harness.rules import RuleId, RuleSnapshot

# ---------- 차단과 이벤트 ----------


USAGE_UNKNOWN = "usage_unknown"  # 모델 사용량을 확인하지 못해 멈춤. 이벤트를 만들지 않는다


@dataclass(frozen=True)
class HookBlock:
    """요청을 멈춘 첫 사유. rule이 없으면 하네스 규칙이 아닌 차단(도구 권한, 호출 순서, 검사 오류)이다."""

    source: str
    reason: str
    result: CheckResult | None = None

    @property
    def rule_id(self) -> str | None:
        return self.result.rule_id if self.result else None

    @property
    def is_policy_block(self) -> bool:
        """규칙 위반으로 기록할 차단인가. 사용량 확인 실패(usage_unknown)는 규칙 ID가 있어도 위반이 아니다."""
        return self.result is not None and self.source != USAGE_UNKNOWN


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
    # used_tokens_today 중 사용량을 모르는 호출을 보수적으로 추정해 더한 부분(실측값이 아님)과 그 호출 수
    estimated_tokens: int = 0
    unknown_calls: int = field(default=0, compare=False)  # 참고용(측정·보고). 판정에는 쓰지 않는다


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
        exam_request_policy: InputPolicy | None = None,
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
        self._exam_request_policy = exam_request_policy
        self._exempted: tuple[str, ...] = ()  # ApprovedRerunHooks만 채운다
        self._guard_phase: str | None = None  # 검사기가 모델을 부를 수 있는 구간: "input" | "output" | "citation"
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
            if block.is_policy_block:
                r = block.result
                self.event = HarnessEvent(
                    event_id=self._new_id(), feature=self.ctx.feature.value, user_id=self.ctx.user_id,
                    thread_id=self.ctx.thread_id, rule_id=r.rule_id.value, rule_version=r.rule_version,
                    outcome=r.outcome.value, reason=r.reason, created_at=self._clock(),
                    request_id=self.ctx.request_id, trace_id=self.ctx.trace_id, exam_session_id=self.ctx.exam_session_id,
                )
        return error(self.block)

    def _from_result(self, source: str, result: CheckResult) -> HarnessBlocked:
        if source == "limit" and result is self.limits.blocked_by and self.limits.block_cause == USAGE_UNKNOWN:
            source = USAGE_UNKNOWN  # 실제 한도 초과가 아니다. 추가 호출과 공개는 막고 위반 이벤트는 남기지 않는다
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
        """PII 마스킹 → 인젝션 → 일일 사용량(LIM-USER-01) → 보안 입력 정책 → 시험 중 정답 요청. 통과하면 safe_message를 돌려준다.

        입력 정책 검사기가 유료 모델을 부를 수 있어 일일 사용량을 먼저 본다(한도 초과면 모델 호출 0회).
        """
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

        # 일일 사용량은 유료 모델 호출(입력 정책 검사기)보다 먼저 본다. 한 번만 검사한다.
        self._check_daily()

        sec_rule = self.snapshot.get(RuleId.PRE_SEC_01)
        # PRE-SEC-01을 끄면 입력 정책 검사기를 부르지 않는다(출력 검사 POST-SEC-02·필수 규칙은 그대로 적용된다)
        if self._input_policy is not None and sec_rule.enabled:
            self._guard_phase = "input"
            try:
                decision = self._input_policy(self.ctx, safe_message)
            except Exception:
                decision = None
            finally:
                self._guard_phase = None
            if self.block is not None:  # 검사기 호출이 토큰 예산 등으로 막혔다
                raise HarnessBlocked(self.block)
            if self.limits.open_calls:
                raise self._stop(HookBlock("input_policy", "정산되지 않은 검사 모델 호출이 있음"))
            # 판단 불가(검사기 오류, 형식 오류)는 장애다. 규칙 위반 이벤트로 남기지 않는다
            if not isinstance(decision, PolicyDecision) or decision.allowed is None:
                raise self._stop(HookBlock("input_policy", "시험·보안 입력 정책 판단 불가"))
            self.input_policy_applied = True
            code = decision.code if isinstance(decision.code, str) and decision.code.isascii() and decision.code.replace("_", "").isalnum() else "unspecified"
            sec = CheckResult(
                sec_rule.rule_id, sec_rule.version, sec_rule.stage,
                Outcome.PASSED if decision.allowed else Outcome.BLOCKED,
                reason=None if decision.allowed else f"공격 실행 요청으로 분류됨 (분류: {code})",
            )
            self.results.append(sec)
            if sec.blocked:
                raise self._from_result("input", sec)

        if self.ctx.is_exam:
            self._check_exam_request(safe_message)

        self._state = _State.RUNNING
        return safe_message

    def _check_exam_request(self, safe_message: str) -> None:
        """POST-EXAM-01(입력). 시험 중 현재 문제의 정답을 달라는 질문은 답을 만들기 전에 막는다.

        출력 검사는 답에 정답이 섞였는지만 본다. 튜터는 문항을 모르므로 이런 질문은 근거를 찾지 못해 안내 문구로
        끝나고, 차단 기록도 남지 않는다. 필수 규칙이라 검사기가 없으면 공개하지 않는다.
        """
        if self._exam_request_policy is None:
            raise self._stop(HookBlock("input_policy", "시험 정답 요청 검사기가 연결되지 않음"))
        self._guard_phase = "input"
        try:
            decision = self._exam_request_policy(self.ctx, safe_message)
        except Exception:
            decision = None
        finally:
            self._guard_phase = None
        if self.block is not None:  # 검사기 호출이 토큰 예산 등으로 막혔다
            raise HarnessBlocked(self.block)
        if self.limits.open_calls:
            raise self._stop(HookBlock("input_policy", "정산되지 않은 검사 모델 호출이 있음"))
        if not isinstance(decision, PolicyDecision) or decision.allowed is None:
            raise self._stop(HookBlock("input_policy", "시험 정답 요청 판단 불가"))
        if decision.allowed:
            return  # 통과 결과는 출력 검사의 POST-EXAM-01이 남긴다
        rule = self.snapshot.get(RuleId.POST_EXAM_01)
        result = CheckResult(
            rule.rule_id, rule.version, rule.stage, Outcome.BLOCKED, reason="시험 중 정답·힌트 요청으로 분류됨",
        )
        self.results.append(result)
        raise self._from_result("input", result)

    def _check_daily(self) -> None:
        """LIM-USER-01. 학습자의 오늘 사용량에 이번 요청 예상치를 더해 본다."""
        token_rule = self.snapshot.get(RuleId.LIM_TOKEN_01)
        requested = token_rule.threshold_value if token_rule.enabled else 0
        try:
            daily = check_daily_usage(self.snapshot, self._daily.used_tokens_today, self._daily.daily_limit, requested)
        except ValueError:
            raise self._stop(HookBlock("input", "일일 사용량 값 오류")) from None
        self.results.append(daily)
        if daily.blocked:
            if self._daily.used_tokens_today is None or self._daily.daily_limit is None:
                # 사용량·상한을 확인하지 못했다. 요청은 막지만 LIM-USER-01 위반 이벤트로 남기지 않는다
                raise self._stop(HookBlock(USAGE_UNKNOWN, daily.reason or "일일 사용량을 확인할 수 없음", daily))
            if self._daily.estimated_tokens and not self._measured_daily_exceeds(requested):
                # 실측 사용량만으로는 상한 안이고, 사용량을 모르는 호출의 보수적 추정분 때문에 넘는다.
                # 일일 상한을 우회하지 못하게 막되 위반으로 기록하지 않는다
                raise self._stop(HookBlock(USAGE_UNKNOWN, "사용량을 확인하지 못한 호출의 추정분을 더하면 일일 상한을 넘음", daily))
            raise self._from_result("input", daily)

    def _measured_daily_exceeds(self, requested: int) -> bool:
        measured = self._daily.used_tokens_today - self._daily.estimated_tokens
        return check_daily_usage(self.snapshot, measured, self._daily.daily_limit, requested).blocked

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

    def before_model(self, estimated_input_tokens: int, max_output_tokens: int, *, purpose: str = "model") -> ModelCallPermit:
        """모델 호출 직전. 예산 안이면 permit을 돌려준다. 호출 후 반드시 after_model 또는 fail_model로 정산한다.

        purpose는 측정용 호출 구분(answer, rewrite, rerank 등)이다. 검사·차단에는 쓰지 않는다.
        """
        self._require_running("before_model")
        try:
            result, permit = self.limits.before_model(estimated_input_tokens, max_output_tokens, purpose=purpose)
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

    # ----- 검사기 모델 호출 -----

    def _require_guard_phase(self, step: str) -> None:
        if self._guard_phase is None:
            raise self._stop(HookBlock("order", f"검사 단계 밖에서 {step} 호출"), HookOrderError)

    def before_guard_model(
        self, estimated_input_tokens: int, max_output_tokens: int, *, purpose: str = "guard",
    ) -> ModelCallPermit:
        """입력 정책·출력 검사기의 모델 호출 직전. 같은 요청의 LIM-TOKEN-01 예산으로 예약한다."""
        if self.block is not None:
            raise HarnessBlocked(self.block)
        self._require_guard_phase("before_guard_model")
        try:
            result, permit = self.limits.before_model(estimated_input_tokens, max_output_tokens, purpose=purpose)
        except ValueError:
            raise self._stop(HookBlock("limit", "토큰 예상치 값 오류")) from None
        if permit is None:
            raise self._from_result("limit", result)
        return permit

    def after_guard_model(self, permit: ModelCallPermit, input_tokens: int | None, output_tokens: int | None) -> None:
        """검사기 모델의 실제 사용량 정산. 상한을 넘었거나 사용량을 모르면 차단한다(그 판정은 쓰지 않는다)."""
        self.after_model(permit, input_tokens, output_tokens)

    def fail_guard_model(self, permit: ModelCallPermit, input_tokens: int | None = None, output_tokens: int | None = None) -> None:
        self.fail_model(permit, input_tokens, output_tokens)

    # ----- 출력 -----

    def check_output(self, answer: str) -> str:
        """최종 출력 검사. 통과하면 공개할 public_answer를 돌려준다. 이후 이 요청의 실행은 모두 거부된다."""
        self._require_running("check_output")
        self._state = _State.FINISHED
        if self.limits.open_calls:
            raise self._stop(HookBlock("output", "정산되지 않은 모델 호출이 있어 공개할 수 없음"))
        self._guard_phase = "output"
        try:
            out = output_checks.check_output(
                self.ctx, self.snapshot, answer,
                exam_question=self._exam_question,
                prior_results=self.results + ([self.limits.blocked_by] if self.limits.blocked_by else []),
                registered_names=self._names,
                semantic_checker=self._semantic,
                exam_semantic_checker=self._exam_semantic,
                require_semantic_check=True,
                exempted_rule_ids=self._exempted,
            )
        except Exception as exc:
            raise self._stop(HookBlock("output", f"출력 검사 오류 ({type(exc).__name__})")) from None
        finally:
            self._guard_phase = None
        if self.block is not None:  # 검사기 호출이 토큰 예산 등으로 막혔다. 먼저 생긴 차단을 그대로 쓴다
            raise HarnessBlocked(self.block)
        if self.limits.open_calls:
            raise self._stop(HookBlock("output", "정산되지 않은 검사 모델 호출이 있어 공개할 수 없음"))
        self.results.extend(out.results)
        if not out.may_publish:
            blocked = out.blocked_by
            if blocked is not None:
                raise self._from_result("output", blocked)
            raise self._stop(HookBlock("output", "공개 가능한 답변 없음"))
        return out.public_answer

    @contextmanager
    def citation_check(self) -> Iterator[None]:
        """출력 검사를 통과한 답변을 인용과 함께 다시 검사하는 구간. 이 안의 검사기 호출도 같은 요청 예산을 쓴다.

        구간을 나갈 때 토큰 상한이나 사용량 미확인으로 막혔으면 HarnessBlocked를 던진다. 그러면 이미 통과한 답변도 공개하지 않는다.
        """
        if self.block is not None:
            raise HarnessBlocked(self.block)
        if self._state is not _State.FINISHED:
            raise self._stop(HookBlock("order", "출력 검사 전에 인용 검사 호출"), HookOrderError)
        self._guard_phase = "citation"
        try:
            yield
        finally:
            self._guard_phase = None
        if self.block is not None:
            raise HarnessBlocked(self.block)
        if self.limits.open_calls:
            raise self._stop(HookBlock("output", "정산되지 않은 검사 모델 호출이 있어 공개할 수 없음"))


def missing_checkers(
    ctx: HarnessContext,
    *,
    input_policy: InputPolicy | None,
    semantic_checker: SemanticChecker | None,
    exam_semantic_checker: ExamSemanticChecker | None = None,
    exam_question: ExamQuestionFacts | None = None,
    require_input_policy: bool = True,
    exam_request_policy: InputPolicy | None = None,
) -> tuple[str, ...]:
    """요청을 시작하기 전에 빠진 검사기 이름을 돌려준다. 비어 있으면 Hook의 필수 검사를 모두 할 수 있다.

    빠진 것이 있으면 호출한 쪽은 그래프를 실행하지 말고 '사용 불가'(설정 오류)로 끝내야 한다. 실행하면 출력 검사가
    검사기 미연결로 막고 POST-SAFE-01·POST-EXAM-01 차단 이벤트가 남는다(실제 정책 위반이 아닌데도).
    이 함수는 검사를 생략하게 하지 않는다. Hook은 그대로 검사기가 없으면 공개하지 않는다.
    """
    missing = []
    if require_input_policy and input_policy is None:
        missing.append("input_policy")
    if semantic_checker is None:
        missing.append("safety")
    if ctx.is_exam:
        if exam_request_policy is None:
            missing.append("exam_request")
        if exam_semantic_checker is None:
            missing.append("exam")
        if exam_question is None:
            missing.append("exam_question")
    return tuple(missing)


def message_digest(message: str) -> str:
    """승인된 질문을 원문 없이 묶기 위한 SHA-256. 재실행에 쓸 질문(tutor_turns.safe_message)으로 만든다."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    return hashlib.sha256(message.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ApprovedExemption:
    """강사가 오탐으로 확정한 신고 한 건에 묶인 1회용 예외. 백엔드가 DB에서 확인한 값으로만 만든다.

    학습자와 질문(다이제스트)에 묶여 있어 다른 사용자나 다른 질문에는 쓸 수 없다.
    """

    report_id: str
    rule_id: str
    learner_id: str
    message_sha256: str

    def __post_init__(self) -> None:
        for name in ("report_id", "learner_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.message_sha256, str) or len(self.message_sha256) != 64:
            raise ValueError("message_sha256 must be a SHA-256 hex digest")
        _exemptions(self.exempted_rule_ids)  # 필수 규칙이면 MandatoryRuleError, 범위 밖이면 RuleConfigError

    @property
    def exempted_rule_ids(self) -> tuple[str, ...]:
        """재실행에서 건너뛸 규칙. POST-EXAM-01 신고는 시험이 끝난 뒤 학습 모드로 실행하므로 건너뛸 것이 없다."""
        return () if self.rule_id == RuleId.POST_EXAM_01 else (self.rule_id,)


class ApprovedRerunHooks(HarnessHooks):
    """승인된 재실행 전용 Hook. 예외 규칙 하나만 건너뛰고 나머지 입력·실행·출력 검사는 그대로 한다.

    요청 하나에만 쓴다(Hook은 입력 검사를 한 번만 받는다). 학습자나 질문이 승인 건과 다르면 실행하지 않는다.
    시스템의 오탐을 복구하는 실행이라 사용량은 시스템이 부담한다. 그래서 학습자 일일 한도(LIM-USER-01)는 대상이
    아니며 daily_usage를 받지 않는다. 요청당 토큰·단계 제한은 그대로다.
    """

    def __init__(self, ctx: HarnessContext, *args, exemption: ApprovedExemption, **kwargs) -> None:
        if not isinstance(exemption, ApprovedExemption):
            raise TypeError("exemption must be ApprovedExemption")
        if not isinstance(ctx, HarnessContext) or ctx.user_id != exemption.learner_id:
            raise ValueError("exemption belongs to another learner")
        if exemption.rule_id == RuleId.POST_EXAM_01 and ctx.is_exam:
            raise ValueError("an exam report can only be rerun after the exam")
        super().__init__(ctx, *args, daily_usage=DailyUsage(None, None), **kwargs)
        self.exemption = exemption
        self._exempted = exemption.exempted_rule_ids

    def check_input(self, message: str) -> str:
        if self.block is None and (not isinstance(message, str) or message_digest(message) != self.exemption.message_sha256):
            raise self._stop(HookBlock("exemption", "승인된 질문과 달라 1회용 예외를 쓸 수 없음"))
        return super().check_input(message)

    def _check_daily(self) -> None:
        rule = self.snapshot.get(RuleId.LIM_USER_01)
        self.results.append(CheckResult(
            rule.rule_id, rule.version, rule.stage, Outcome.PASSED, reason="시스템 사용량이라 학습자 일일 한도 대상 아님",
        ))
