from dataclasses import replace

import pytest

from app.safety.harness.context import Outcome, build_context
from app.safety.harness.limits import RequestLimits, check_daily_usage
from app.safety.harness.rules import INITIAL_RULE_VERSIONS, RuleId, RuleSnapshot


def snapshot(**overrides):
    """overrides: {RuleId: {필드: 값}}. 바꾼 규칙은 버전 2로 만든다."""
    rules = {v.rule_id: v for v in INITIAL_RULE_VERSIONS}
    rules[RuleId.LIM_TOKEN_01] = replace(rules[RuleId.LIM_TOKEN_01], threshold_value=4000)  # 한도 동작은 초기값과 무관하게 4000으로 확인한다
    for rule_id, changes in overrides.items():
        rules[RuleId(rule_id)] = replace(rules[RuleId(rule_id)], version=2, **changes)
    return RuleSnapshot(rules)


def ctx(request_id="req_0000000000000001"):
    return build_context(
        user_id="u-learner-1", course_id="saa", feature="tutor", requested_mode="study",
        request_id=request_id, trace_id="trace-1", completed_unit_ids={"saa-u1"}, active_exam=None,
    )


def limits(snap=None, request_id="req_0000000000000001"):
    return RequestLimits(ctx(request_id), snap or snapshot())


# ---------- LIM-STEP-01 ----------


def test_steps_up_to_limit_pass_and_next_is_blocked():
    lim = limits()
    results = [lim.before_step() for _ in range(8)]
    assert all(r.outcome is Outcome.PASSED for r in results)
    assert lim.steps == 8
    ninth = lim.before_step()
    assert ninth.blocked and ninth.rule_id == "LIM-STEP-01"
    assert lim.steps == 8  # 막힌 단계는 실행하지 않았으므로 세지 않는다
    assert not lim.may_proceed


def test_step_limit_comes_from_snapshot():
    lim = limits(snapshot(**{"LIM-STEP-01": {"threshold_value": 2}}))
    assert not lim.before_step().blocked
    assert not lim.before_step().blocked
    result = lim.before_step()
    assert result.blocked and result.rule_version == 2


def test_llm_calls_and_steps_are_counted_separately():
    lim = limits()
    lim.before_step()
    for _ in range(3):
        _, permit = lim.before_model(100, 100)
        lim.after_model(permit, 50, 50)
    assert (lim.steps, lim.llm_calls) == (1, 3)


def test_disabled_step_rule_still_counts_steps():
    lim = limits(snapshot(**{"LIM-STEP-01": {"enabled": False}}))
    for _ in range(12):
        assert not lim.before_step().blocked
    assert lim.steps == 12


# ---------- LIM-TOKEN-01 ----------


def test_actual_tokens_accumulate_across_calls():
    lim = limits()
    for used_in, used_out in [(900, 200), (700, 300), (400, 100)]:
        result, permit = lim.before_model(500, 300)
        assert not result.blocked
        assert not lim.after_model(permit, used_in, used_out).blocked
    assert (lim.input_tokens, lim.output_tokens, lim.total_tokens) == (2000, 600, 2600)


def test_budget_shortage_blocks_before_model_call():
    lim = limits()
    _, permit = lim.before_model(1000, 500)
    lim.after_model(permit, 2500, 900)  # 3400 사용
    result, permit = lim.before_model(400, 300)  # 3400 + 700 > 4000
    assert result.blocked and permit is None
    assert "예산 부족" in result.reason
    assert lim.llm_calls == 1


def test_budget_boundary_allows_exact_limit():
    lim = limits()
    result, permit = lim.before_model(3000, 1000)  # 정확히 4000
    assert not result.blocked
    assert not lim.after_model(permit, 3000, 1000).blocked
    assert lim.total_tokens == 4000
    result, _ = lim.before_model(0, 1)
    assert result.blocked


def test_actual_usage_over_limit_blocks_response_and_later_calls():
    lim = limits()
    _, permit = lim.before_model(1000, 1000)
    result = lim.after_model(permit, 3500, 600)  # 예상보다 많이 씀: 4100 > 4000
    assert result.blocked and "실제 4100" in result.reason
    assert not lim.may_proceed
    assert lim.before_model(1, 1)[0].blocked
    assert lim.before_step().blocked


def test_estimate_and_actual_are_not_double_counted():
    lim = limits()
    _, permit = lim.before_model(2000, 1500)  # 예약 3500
    assert lim.total_tokens == 0
    lim.after_model(permit, 1200, 300)
    assert lim.total_tokens == 1500  # 예약분이 아니라 실제 값만
    result, _ = lim.before_model(1000, 1000)  # 1500 + 2000 <= 4000
    assert not result.blocked


def test_open_reservations_count_for_parallel_calls():
    lim = limits()
    first, p1 = lim.before_model(1500, 1000)
    second, p2 = lim.before_model(1500, 1000)  # 2500 + 2500 > 4000
    assert not first.blocked and second.blocked and p2 is None
    assert lim.after_model(p1, 1500, 1000).blocked  # 이미 차단된 요청은 계속 차단


def test_retries_share_the_request_budget():
    lim = limits()
    for _ in range(3):  # 같은 요청의 재시도 3회
        result, permit = lim.before_model(800, 400)
        assert not result.blocked
        lim.after_model(permit, 800, 400)
    assert lim.total_tokens == 3600 and lim.llm_calls == 3
    assert lim.before_model(800, 400)[0].blocked


def test_permit_cannot_be_settled_twice_or_by_another_request():
    a, b = limits(), limits(request_id="req_0000000000000002")
    _, permit = a.before_model(10, 10)
    a.after_model(permit, 5, 5)
    with pytest.raises(ValueError):
        a.after_model(permit, 5, 5)
    _, other = a.before_model(10, 10)
    with pytest.raises(ValueError):
        b.after_model(other, 5, 5)
    assert b.total_tokens == 0


def test_disabled_token_rule_still_records_usage():
    lim = limits(snapshot(**{"LIM-TOKEN-01": {"enabled": False}}))
    result, permit = lim.before_model(5000, 5000)
    assert not result.blocked and result.rule_version == 2
    assert not lim.after_model(permit, 6000, 100).blocked
    assert lim.total_tokens == 6100


def test_token_limit_comes_from_snapshot():
    lim = limits(snapshot(**{"LIM-TOKEN-01": {"threshold_value": 1000}}))
    result, _ = lim.before_model(800, 300)
    assert result.blocked and "상한 1000" in result.reason and result.rule_version == 2


def test_missing_usage_is_not_treated_as_zero():
    lim = limits()
    _, permit = lim.before_model(100, 100)
    result = lim.after_model(permit, None, 50)
    assert result.blocked and "확인할 수 없음" in result.reason
    assert not lim.usage_known
    assert (lim.input_tokens, lim.output_tokens) == (0, 50)  # 확인된 출력 50은 보존, 전체는 미확인
    assert lim.before_model(1, 1)[0].blocked


def test_missing_usage_blocks_even_when_token_rule_disabled():
    lim = limits(snapshot(**{"LIM-TOKEN-01": {"enabled": False}}))
    _, permit = lim.before_model(100, 100)
    assert lim.after_model(permit, 10, None).blocked


@pytest.mark.parametrize("bad", [-1, 1.5, "10", True, None])
def test_invalid_token_values_are_rejected(bad):
    lim = limits()
    with pytest.raises(ValueError):
        lim.before_model(bad, 10)
    _, permit = lim.before_model(10, 10)
    if bad is not None:
        with pytest.raises(ValueError):
            lim.after_model(permit, bad, 0)
        assert permit.call_no in lim._reserved  # 거부된 값으로 정산되지 않음


def test_max_output_tokens_must_be_positive():
    with pytest.raises(ValueError):
        limits().before_model(10, 0)


def test_requests_do_not_share_state():
    a, b = limits(), limits(request_id="req_0000000000000002")
    for _ in range(8):
        a.before_step()
    _, permit = a.before_model(2000, 2000)
    a.after_model(permit, 3000, 1000)
    assert a.before_step().blocked
    assert (b.steps, b.total_tokens, b.llm_calls) == (0, 0, 0)
    assert b.may_proceed and not b.before_step().blocked


def test_blocked_request_keeps_first_reason():
    lim = limits(snapshot(**{"LIM-STEP-01": {"threshold_value": 1}}))
    lim.before_step()
    first = lim.before_step()
    assert lim.before_model(10, 10)[0] is first
    assert first.rule_id == "LIM-STEP-01"


# ---------- LIM-USER-01 ----------


@pytest.mark.parametrize(
    ("used", "limit", "requested", "blocked"),
    [
        (49_999, 50_000, 0, False),
        (50_000, 50_000, 0, True),
        (50_001, 50_000, 0, True),
        (46_000, 50_000, 4_000, False),
        (46_001, 50_000, 4_000, True),
        (0, 0, 0, True),
    ],
)
def test_daily_usage_boundary(used, limit, requested, blocked):
    result = check_daily_usage(snapshot(), used, limit, requested)
    assert result.blocked is blocked
    assert result.rule_id == "LIM-USER-01"


@pytest.mark.parametrize(("used", "limit"), [(None, 50_000), (100, None), (None, None)])
def test_unknown_daily_usage_is_blocked(used, limit):
    result = check_daily_usage(snapshot(), used, limit)
    assert result.blocked and "확인할 수 없음" in result.reason


@pytest.mark.parametrize(("used", "limit", "requested"), [(-1, 10, 0), (1, -10, 0), (1.5, 10, 0), (1, 10, -5), (True, 10, 0)])
def test_invalid_daily_usage_values_are_rejected(used, limit, requested):
    with pytest.raises(ValueError):
        check_daily_usage(snapshot(), used, limit, requested)


def test_disabled_daily_rule_passes_with_version():
    result = check_daily_usage(snapshot(**{"LIM-USER-01": {"enabled": False}}), 999_999, 10)
    assert not result.blocked and result.rule_version == 2


# ---------- 호출 실패·취소 (STEP 5 보완) ----------


def test_failed_call_with_known_usage_is_counted_and_released():
    lim = limits()
    _, permit = lim.before_model(1000, 1000)
    result = lim.fail_model(permit, 1000, 0)  # 타임아웃: 입력만 과금
    assert not result.blocked
    assert (lim.open_calls, lim.total_tokens, lim.usage_known) == (0, 1000, True)
    retry, _ = lim.before_model(1000, 1000)  # 재시도는 같은 예산에서 허용
    assert not retry.blocked


def test_failed_call_with_unknown_usage_is_not_zero():
    lim = limits()
    _, permit = lim.before_model(1000, 1000)
    result = lim.fail_model(permit)  # 취소·예외로 사용량 모름
    assert result.blocked and "실패한 모델 호출" in result.reason
    assert lim.open_calls == 0 and lim.total_tokens == 0 and not lim.usage_known
    assert lim.before_model(1, 1)[0].blocked


def test_failed_call_over_limit_blocks():
    lim = limits()
    _, permit = lim.before_model(1000, 1000)
    assert lim.fail_model(permit, 4001, 0).blocked


def test_unsettled_call_is_visible_until_settled():
    lim = limits()
    _, permit = lim.before_model(10, 10)
    assert lim.open_calls == 1
    try:
        raise TimeoutError
    except TimeoutError:
        lim.fail_model(permit)
    assert lim.open_calls == 0
    with pytest.raises(ValueError):
        lim.after_model(permit, 1, 1)  # 실패 처리한 호출은 다시 정산할 수 없음


def test_fail_model_rejects_invalid_values_without_releasing():
    lim = limits()
    _, permit = lim.before_model(10, 10)
    with pytest.raises(ValueError):
        lim.fail_model(permit, -1, 0)
    assert lim.open_calls == 1


# ---------- 부분 사용량·asyncio 동시 호출 (STEP 6 보완) ----------


@pytest.mark.parametrize(("used_in", "used_out", "expected"), [(700, None, (700, 0)), (None, 300, (0, 300))])
def test_partial_usage_keeps_known_part_and_blocks(used_in, used_out, expected):
    lim = limits()
    _, permit = lim.before_model(1000, 1000)
    result = lim.after_model(permit, used_in, used_out)
    assert result.blocked and not lim.usage_known
    assert (lim.input_tokens, lim.output_tokens) == expected
    assert lim.open_calls == 0
    assert lim.before_model(1, 1)[0].blocked


def test_partial_usage_on_failure_is_kept():
    lim = limits()
    _, permit = lim.before_model(1000, 1000)
    assert lim.fail_model(permit, 900, None).blocked
    assert lim.input_tokens == 900 and not lim.usage_known


def test_partial_usage_invalid_known_value_is_rejected():
    lim = limits()
    _, permit = lim.before_model(10, 10)
    with pytest.raises(ValueError):
        lim.after_model(permit, -5, None)
    assert lim.open_calls == 1


def test_asyncio_concurrent_calls_share_one_budget():
    import asyncio

    lim = limits()

    async def call(n):
        result, permit = lim.before_model(1000, 500)
        if result.blocked:
            return False
        await asyncio.sleep(0)  # 다른 호출이 끼어들 수 있는 지점
        lim.after_model(permit, 1000, 500)
        return True

    async def main():
        return await asyncio.gather(*(call(n) for n in range(4)))

    allowed = asyncio.run(main())
    assert allowed.count(True) == 2  # 1500 × 2 = 3000, 세 번째 예약은 4500 > 4000
    assert lim.total_tokens == 3000 and lim.open_calls == 0
