"""요청당 토큰 사용량 측정 집계. 실제 LLM 평가에서 LIM-TOKEN-01 기본값(4000/8000)을 정할 근거를 만든다.

요청 하나가 끝나면 sample_from_hooks(hooks)로 표본을 남기고, summarize(samples)로 집계한다.
- 호출 구분(purpose)별 입력·출력 토큰의 최대값, 평균, p95
- 요청당 합계의 최대값, 평균, p95
- 실제 한도 초과 비율과 사용량 확인 실패 비율(따로 센다)
- 후보 상한(예: 4000, 8000)을 넘는 요청 비율

원문(질문·답변)은 담지 않는다. 사용량을 모르는 호출은 0으로 보지 않고 미확인으로 센다.
mock 표본은 실제 측정값으로 내보내지 않는다.

주의: 현재 상한에서 막힌 요청은 중간에 멈추므로 합계가 실제 필요량보다 작다. 후보 상한 비교는 측정할 때
상한을 충분히 크게 둔(측정 전용 설정) 표본으로 해야 한다. 운영 DB 설정은 바꾸지 않는다.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from app.safety.harness.hooks import USAGE_UNKNOWN, HarnessHooks
from app.safety.harness.limits import CallUsage
from app.safety.harness.rules import RuleId


class SampleSource(StrEnum):
    MOCK = "mock"
    REAL = "real"


@dataclass(frozen=True)
class RequestUsageSample:
    request_id: str
    feature: str
    calls: tuple[CallUsage, ...]
    token_limit: int | None  # 측정 당시 LIM-TOKEN-01 값. 비활성화면 None
    outcome: str  # completed | limit_exceeded | usage_unknown | blocked(다른 이유)

    @property
    def usage_known(self) -> bool:
        return all(c.input_tokens is not None and c.output_tokens is not None for c in self.calls if c.status != "open")

    @property
    def total_tokens(self) -> int | None:
        if not self.usage_known:
            return None
        return sum((c.input_tokens or 0) + (c.output_tokens or 0) for c in self.calls)


def sample_from_hooks(hooks: HarnessHooks) -> RequestUsageSample:
    rule = hooks.snapshot.get(RuleId.LIM_TOKEN_01)
    block = hooks.block
    if block is None:
        outcome = "completed"
    elif block.source == USAGE_UNKNOWN:
        outcome = USAGE_UNKNOWN
    elif block.rule_id == "LIM-TOKEN-01":
        outcome = "limit_exceeded"
    else:
        outcome = "blocked"
    return RequestUsageSample(
        hooks.ctx.request_id, hooks.ctx.feature.value, hooks.limits.calls,
        int(rule.threshold_value) if rule.enabled else None, outcome,
    )


@dataclass(frozen=True)
class Stat:
    count: int
    max: int | None
    mean: float | None
    p95: int | None


def _stat(values: Sequence[int]) -> Stat:
    if not values:
        return Stat(0, None, None, None)
    ordered = sorted(values)
    rank = max(1, math.ceil(0.95 * len(ordered)))  # nearest-rank p95
    return Stat(len(ordered), ordered[-1], sum(ordered) / len(ordered), ordered[rank - 1])


@dataclass(frozen=True)
class PurposeSummary:
    purpose: str
    calls: int
    unknown_calls: int
    failed_calls: int
    input_tokens: Stat
    output_tokens: Stat


@dataclass(frozen=True)
class UsageSummary:
    source: SampleSource
    requests: int
    known_requests: int
    per_request_total: Stat
    by_purpose: tuple[PurposeSummary, ...]
    limit_exceeded_rate: float | None
    usage_unknown_rate: float | None
    over_candidate: dict[int, float | None]  # 후보 상한 → 사용량이 확인된 요청 중 그 상한을 넘는 비율


def summarize(
    samples: Iterable[RequestUsageSample], *, source: SampleSource | str, candidate_limits: Sequence[int] = (4000, 8000),
) -> UsageSummary:
    samples = list(samples)
    ids = [s.request_id for s in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate request sample")
    purposes: dict[str, list[CallUsage]] = {}
    for sample in samples:
        for call in sample.calls:
            purposes.setdefault(call.purpose, []).append(call)
    by_purpose = tuple(
        PurposeSummary(
            purpose, len(calls),
            sum(1 for c in calls if c.status != "open" and (c.input_tokens is None or c.output_tokens is None)),
            sum(1 for c in calls if c.status == "failed"),
            _stat([c.input_tokens for c in calls if c.input_tokens is not None]),
            _stat([c.output_tokens for c in calls if c.output_tokens is not None]),
        )
        for purpose, calls in sorted(purposes.items())
    )
    totals = [s.total_tokens for s in samples if s.total_tokens is not None]
    n = len(samples)
    return UsageSummary(
        source=SampleSource(source),
        requests=n,
        known_requests=len(totals),
        per_request_total=_stat(totals),
        by_purpose=by_purpose,
        limit_exceeded_rate=(sum(s.outcome == "limit_exceeded" for s in samples) / n) if n else None,
        usage_unknown_rate=(sum(s.outcome == USAGE_UNKNOWN for s in samples) / n) if n else None,
        over_candidate={
            limit: (sum(t > limit for t in totals) / len(totals)) if totals else None for limit in candidate_limits
        },
    )
