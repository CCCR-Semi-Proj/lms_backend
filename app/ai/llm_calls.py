"""기능별 LLM 호출 공통 모듈: 모델 조회 → (토큰 예약) → 호출 → (정산) → 사용량 기록.

AI 기능(튜터, 채점, 출제, 이의신청, 오탐 판정)이 같은 순서로 모델을 부르고 llm_usage를 남기도록 한다.
특정 기능에 묶이지 않는다. 기능 이름(feature)과 호출 주체(CallOwner)만 받는다.

책임 나누기(같은 호출을 두 번 예약하거나 두 번 기록하지 않게):
- 모델 호출 구현은 app.ai.tutor.litellm_aux.LiteLLMAuxModel(AuxLLM)을 그대로 쓴다. 이 모듈은 호출을 감쌀 뿐이다.
- 요청당 토큰 예약·정산은 budget(RequestLimits처럼 before_model/after_model/fail_model을 가진 것) 한 곳에서만 한다.
  튜터의 검사기 호출처럼 HarnessHooks가 예산을 쥐는 경우에는 budget을 넘기지 않고 GuardMeter가 예약한다.
- llm_usage 기록은 CallResult.record() 한 곳에서만 한다. 호출마다 usage_id를 한 번 정하고, 같은 결과를 두 번
  기록해도(재시도 코드, 중복 호출) DB에는 한 행만 남는다(ON CONFLICT DO NOTHING).
- 학습자 호출은 user_id를 남겨 일일 사용량(LIM-USER-01)에 들어간다. 시스템 호출(오탐 판정, 이의신청 재평가)은
  user_id를 비워 학습자 할당량에서 빼고, 시스템 전체 사용량·비용에는 들어간다.

사용량을 모르는 응답(usage 없음)은 0으로 기록하지 않는다. 토큰과 비용을 NULL로 남기고 usage_known=False로 알린다.
추정값을 실제 사용량 칸에 쓰지 않는다. 공급자 실패는 기록하지 않는다(응답이 없어 사용량을 알 수 없다).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from secrets import token_hex
from time import monotonic
from typing import Any, Protocol

from psycopg import Connection

from app.ai.tokens import count_tokens
from app.ai.tutor.litellm_aux import LiteLLMAuxModel
from app.ai.tutor.ports import AuxLLM, AuxReply

TOKEN_MARGIN = 1.2


class LLMCallError(RuntimeError):
    """호출을 끝내지 못했다. 메시지에는 프롬프트·응답 원문·공급자 오류 원문을 넣지 않는다."""

    code = "llm_error"

    def __init__(self, code: str | None = None) -> None:
        super().__init__(code or self.code)
        if code:
            self.code = code


class ModelNotConfigured(LLMCallError):
    """관리자가 이 기능에 모델을 고르지 않았다. 설정 문제이며 정책 차단이 아니다."""

    code = "model_not_configured"


class ProviderError(LLMCallError):
    """공급자 호출 실패(네트워크, 인증, 시간 초과, 잘못된 사용량 값). 정책 차단이 아니다."""

    code = "provider_error"


class BudgetRefused(LLMCallError):
    """요청 토큰 예산(LIM-TOKEN-01)이 호출 전에 거절했다. 모델은 부르지 않았다.

    cause는 limit_exceeded(실제 상한 초과, 규칙 위반) 또는 usage_unknown(앞선 사용량을 몰라 멈춤, 위반 아님).
    """

    code = "budget_refused"

    def __init__(self, cause: str | None) -> None:
        super().__init__()
        self.cause = cause or "limit_exceeded"


@dataclass(frozen=True)
class FeatureModel:
    """최신 설정 버전에서 기능에 고른 모델과 단가(1천 토큰당 USD)."""

    feature: str
    model_id: str
    config_version: int
    input_per_1k_usd: Decimal
    output_per_1k_usd: Decimal

    def cost(self, input_tokens: int | None, output_tokens: int | None) -> Decimal | None:
        """사용량을 하나라도 모르면 None. 모르는 값을 0으로 계산하지 않는다."""
        if input_tokens is None or output_tokens is None:
            return None
        return (input_tokens * Decimal(self.input_per_1k_usd) + output_tokens * Decimal(self.output_per_1k_usd)) / 1000

    def as_row(self) -> dict:
        """기존 dict 모양(app.ai.hitl.feature_model 호환)."""
        return {
            "config_version": self.config_version, "model_id": self.model_id,
            "input_per_1k_usd": self.input_per_1k_usd, "output_per_1k_usd": self.output_per_1k_usd,
        }


def load_feature_model(db: Connection, feature: str) -> FeatureModel | None:
    """기능에 고른 모델. 고르지 않았거나 설정 버전이 없으면 None."""
    row = db.execute(
        """
        SELECT f.config_version, f.model_id, m.input_per_1k_usd, m.output_per_1k_usd
        FROM feature_models f JOIN llm_models m USING (model_id)
        WHERE f.feature = %s AND f.config_version = (SELECT max(config_version) FROM model_configs)
        """,
        (feature,),
    ).fetchone()
    if row is None:
        return None
    get = row.__getitem__ if isinstance(row, dict) else dict(zip(
        ("config_version", "model_id", "input_per_1k_usd", "output_per_1k_usd"), row, strict=True,
    )).__getitem__
    return FeatureModel(
        feature, get("model_id"), get("config_version"), Decimal(get("input_per_1k_usd")),
        Decimal(get("output_per_1k_usd")),
    )


def require_feature_model(db: Connection, feature: str) -> FeatureModel:
    model = load_feature_model(db, feature)
    if model is None:
        raise ModelNotConfigured()
    return model


@dataclass(frozen=True)
class CallOwner:
    """호출 주체. user_id가 None이면 시스템 호출(학습자 일일 할당량에서 빠진다)."""

    request_id: str
    trace_id: str = field(default_factory=lambda: token_hex(16))
    user_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("request_id", "trace_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.user_id is not None and (not isinstance(self.user_id, str) or not self.user_id.strip()):
            raise ValueError("user_id must be a non-empty string or None")

    @classmethod
    def learner(cls, user_id: str, request_id: str, trace_id: str) -> "CallOwner":
        return cls(request_id, trace_id, user_id)

    @classmethod
    def system(cls, request_id: str, trace_id: str | None = None) -> "CallOwner":
        return cls(request_id, trace_id or token_hex(16), None)

    @property
    def is_system(self) -> bool:
        return self.user_id is None


@dataclass(frozen=True)
class UsageRecord:
    """llm_usage 한 행. 토큰을 모르면 None(비용도 None)."""

    usage_id: str
    feature: str
    model_id: str
    config_version: int
    user_id: str | None
    request_id: str
    trace_id: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int
    cost_usd: Decimal | None

    @property
    def usage_known(self) -> bool:
        return self.input_tokens is not None and self.output_tokens is not None


def record_usage(db: Connection, usage: UsageRecord) -> bool:
    """llm_usage에 남긴다. 같은 usage_id는 한 번만 들어간다. 새로 넣었으면 True."""
    row = db.execute(
        """
        INSERT INTO llm_usage (
            usage_id, user_id, model_id, feature, config_version, request_id, trace_id,
            input_tokens, output_tokens, latency_ms, cost_usd, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, clock_timestamp())
        ON CONFLICT (usage_id) DO NOTHING RETURNING usage_id
        """,
        (
            usage.usage_id, usage.user_id, usage.model_id, usage.feature, usage.config_version, usage.request_id,
            usage.trace_id, usage.input_tokens, usage.output_tokens, usage.latency_ms, usage.cost_usd,
        ),
    ).fetchone()
    return row is not None


class Budget(Protocol):
    """요청 단위 토큰 예산. app.safety.harness.limits.RequestLimits가 이 모양이다."""

    block_cause: str | None

    def before_model(self, estimated_input_tokens: int, max_output_tokens: int, *, purpose: str = ...) -> tuple[Any, Any]: ...

    def after_model(self, permit: Any, input_tokens: int | None, output_tokens: int | None) -> Any: ...

    def fail_model(self, permit: Any, input_tokens: int | None = None, output_tokens: int | None = None) -> Any: ...


@dataclass
class CallResult:
    """공급자가 응답한 호출 한 건.

    usable이 False면 응답을 쓰지 않는다: 사용량을 모르거나(usage_unknown) 예산 상한을 넘었다(limit_exceeded).
    그래도 실제로 쓴 토큰은 record()로 남긴다.
    """

    reply: AuxReply
    model: FeatureModel
    usage: UsageRecord
    budget_cause: str | None = None  # 정산 결과가 막혔으면 그 원인
    _recorded: bool = field(default=False, repr=False)

    @property
    def usage_known(self) -> bool:
        return self.usage.usage_known

    @property
    def usable(self) -> bool:
        return self.usage_known and self.budget_cause is None

    def record(self, db: Connection) -> bool:
        """llm_usage에 한 번만 남긴다. 두 번째 호출은 아무것도 하지 않는다."""
        if self._recorded:
            return False
        inserted = record_usage(db, self.usage)
        self._recorded = True
        return inserted


def estimate_input_tokens(prompt: str, margin: float = TOKEN_MARGIN) -> int:
    """예약용 입력 토큰 추정치. 실제 사용량으로 기록하지 않는다."""
    return math.ceil(count_tokens(prompt) * margin)


def default_model(model_id: str, *, json_output: bool = False) -> AuxLLM:
    return LiteLLMAuxModel(model_id, json_output=json_output)


def _validate_usage(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ProviderError("invalid_usage")
    return value


def call_model(
    model: FeatureModel,
    owner: CallOwner,
    prompt: str,
    max_output_tokens: int,
    *,
    client: AuxLLM | None = None,
    model_for: Callable[[str], AuxLLM] | None = None,
    budget: Budget | None = None,
    purpose: str = "model",
    estimate: Callable[[str], int] = estimate_input_tokens,
    clock: Callable[[], float] = monotonic,
) -> CallResult:
    """모델 한 번 호출. DB를 쓰지 않는다(기록은 호출자가 CallResult.record(db)로 한다).

    - budget이 있으면 호출 전에 예약하고, 거절되면 BudgetRefused(모델 호출 0회).
    - 공급자 예외나 잘못된 사용량 값은 예약을 풀고 ProviderError. 원문은 담지 않는다.
    - 응답 후 정산이 막혀도(사용량 미확인, 상한 초과) 예외 대신 CallResult(usable=False)를 돌려준다.
    """
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be a non-empty string")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError("max_output_tokens must be a positive integer")
    llm = client or (model_for or default_model)(model.model_id)
    permit = None
    if budget is not None:
        result, permit = budget.before_model(estimate(prompt), max_output_tokens, purpose=purpose)
        if permit is None:
            raise BudgetRefused(budget.block_cause)
    started = clock()
    try:
        reply = llm.complete(prompt=prompt, max_output_tokens=max_output_tokens)
        input_tokens = _validate_usage(reply.input_tokens)
        output_tokens = _validate_usage(reply.output_tokens)
    except BaseException as exc:
        if permit is not None:
            budget.fail_model(permit)
        if isinstance(exc, Exception):
            raise ProviderError(exc.code if isinstance(exc, ProviderError) else None) from None
        raise
    latency_ms = max(0, round((clock() - started) * 1000))
    cause = None
    if permit is not None:
        settled = budget.after_model(permit, input_tokens, output_tokens)
        if getattr(settled, "blocked", False):
            cause = budget.block_cause or "limit_exceeded"
    usage = UsageRecord(
        usage_id=f"usage-{token_hex(16)}", feature=model.feature, model_id=model.model_id,
        config_version=model.config_version, user_id=owner.user_id, request_id=owner.request_id,
        trace_id=owner.trace_id, input_tokens=input_tokens, output_tokens=output_tokens, latency_ms=latency_ms,
        cost_usd=model.cost(input_tokens, output_tokens),
    )
    return CallResult(reply, model, usage, cause)
