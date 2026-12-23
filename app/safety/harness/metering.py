"""검사기 모델 호출을 요청의 토큰 예산(LIM-TOKEN-01)에 묶는 어댑터.

입력 정책·응답 안전성·시험 정답 검사기는 Hook의 check_input / check_output 안에서 모델을 부른다.
GuardMeter로 감싼 모델은 호출 전에 같은 요청의 예산을 예약하고, 호출 뒤 실제 사용량으로 정산한다.
예산이 부족하면 모델을 부르지 않고 HarnessBlocked(LIM-TOKEN-01)를 올린다. 사용량을 모르면 0으로 보지 않는다.

사용 순서(요청마다):
    meter = GuardMeter(estimate)
    guard_model = meter.wrap(model)        # 검사기에 이 모델을 준다
    hooks = HarnessHooks(...); meter.bind(hooks)

llm_usage 기록(일일 사용량)은 감싼 모델(예: MeteredAuxModel)이 그대로 한다. 이 어댑터는 요청 예산만 다룬다.
"""

from collections.abc import Callable
from typing import Any, Protocol

from app.safety.harness.hooks import HarnessHooks


class _CompletionModel(Protocol):
    def complete(self, *, prompt: str, max_output_tokens: int) -> Any: ...


class GuardMeterError(RuntimeError):
    """Hook에 연결되지 않은 상태에서 검사기 모델을 불렀다."""


class GuardMeter:
    def __init__(self, estimate_input_tokens: Callable[[str], int]) -> None:
        self._estimate = estimate_input_tokens
        self._hooks: HarnessHooks | None = None

    def bind(self, hooks: HarnessHooks) -> HarnessHooks:
        if not isinstance(hooks, HarnessHooks):
            raise TypeError("hooks must be HarnessHooks")
        if self._hooks is not None and self._hooks is not hooks:
            raise GuardMeterError("meter is already bound to another request")
        self._hooks = hooks
        return hooks

    def wrap(self, model: _CompletionModel, purpose: str = "guard") -> "MeteredGuardModel":
        """purpose: input_policy, safety, exam, citation 등 측정용 이름."""
        return MeteredGuardModel(self, model, purpose)

    @property
    def hooks(self) -> HarnessHooks:
        if self._hooks is None:
            raise GuardMeterError("guard model used before the request hooks were bound")
        return self._hooks


class MeteredGuardModel:
    def __init__(self, meter: GuardMeter, model: _CompletionModel, purpose: str = "guard") -> None:
        self._meter = meter
        self._model = model
        self._purpose = purpose

    def complete(self, *, prompt: str, max_output_tokens: int):
        hooks = self._meter.hooks
        permit = hooks.before_guard_model(self._meter._estimate(prompt), max_output_tokens, purpose=self._purpose)
        try:
            reply = self._model.complete(prompt=prompt, max_output_tokens=max_output_tokens)
        except Exception:
            hooks.fail_guard_model(permit)
            raise
        hooks.after_guard_model(
            permit, getattr(reply, "input_tokens", None), getattr(reply, "output_tokens", None),
        )
        return reply
