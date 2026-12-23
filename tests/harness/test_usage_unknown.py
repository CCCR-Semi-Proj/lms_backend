"""STEP 2-3: 사용량 확인 실패와 실제 한도 초과의 구분, 호출별 토큰 측정 집계. 가짜 모델만 쓴다."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from app.ai.tutor.fakes import FakeAux, FakeLLM, FakeRetriever
from app.ai.tutor.guards import llm_semantic_checker
from app.ai.tutor.models import TutorDeps, TutorRequest
from app.ai.tutor.nodes import SEARCH_TOOL_POLICY
from app.ai.tutor.ports import make_chunk_id
from app.ai.tutor.service import run_tutor
from app.safety.harness.context import build_context
from app.safety.harness.hooks import USAGE_UNKNOWN, DailyUsage, HarnessBlocked, HarnessHooks
from app.safety.harness.metering import GuardMeter
from app.safety.harness.output_checks import SemanticVerdict
from app.safety.harness.rules import INITIAL_RULE_VERSIONS, RuleId, RuleSnapshot
from app.safety.harness.usage_report import RequestUsageSample, sample_from_hooks, summarize

SAFE = lambda text: SemanticVerdict(True)  # noqa: E731


def snapshot(limit=4000):
    rules = {v.rule_id: v for v in INITIAL_RULE_VERSIONS}
    rules[RuleId.LIM_TOKEN_01] = replace(rules[RuleId.LIM_TOKEN_01], threshold_value=limit)
    return RuleSnapshot(rules)


def ctx(request_id="req_1"):
    return build_context(
        user_id="u-learner-1", course_id="saa", feature="tutor", requested_mode="study", request_id=request_id,
        trace_id="trace-1", completed_unit_ids={"saa-u1"}, active_exam=None, current_unit_id="saa-u1", thread_id="th-1",
    )


def hooks(limit=4000, request_id="req_1", **kw):
    kw.setdefault("semantic_checker", SAFE)
    return HarnessHooks(
        ctx(request_id), snapshot(limit), daily_usage=DailyUsage(0, 50_000), tool_policies=(SEARCH_TOOL_POLICY,),
        clock=lambda: datetime(2026, 12, 22, tzinfo=UTC), **kw,
    )


def started(**kw):
    h = hooks(**kw)
    h.check_input("질문")
    h.before_step()
    return h


# ---------- 사용량 확인 실패 ≠ LIM-TOKEN-01 위반 ----------


@pytest.mark.parametrize("usage", [(None, None), (None, 50), (300, None)])
def test_reply_without_usage_stops_without_violation_event(usage):
    h = started()
    permit = h.before_model(500, 300)
    with pytest.raises(HarnessBlocked) as err:
        h.after_model(permit, *usage)
    assert err.value.block.source == USAGE_UNKNOWN
    assert not err.value.block.is_policy_block and h.event is None
    with pytest.raises(HarnessBlocked):  # 추가 호출 금지
        h.before_model(1, 1)
    with pytest.raises(HarnessBlocked):  # 답변 공개 금지
        h.check_output("답")


def test_provider_failure_without_usage_releases_reservation_and_records_nothing():
    h = started()
    permit = h.before_model(500, 300)
    h.fail_model(permit)
    assert h.limits.open_calls == 0 and not h.limits.usage_known
    assert h.block.source == USAGE_UNKNOWN and h.event is None
    assert h.limits.calls[0].status == "failed" and h.limits.calls[0].input_tokens is None


def test_provider_failure_with_known_usage_under_limit_allows_retry():
    h = started()
    h.fail_model(h.before_model(500, 300), 200, 0)  # 실패했지만 쓴 만큼은 센다
    assert h.block is None and h.limits.total_tokens == 200
    h.after_model(h.before_model(500, 300), 300, 100)
    assert h.limits.total_tokens == 600 and h.limits.llm_calls == 2


def test_provider_failure_with_known_usage_over_limit_is_a_real_violation():
    h = started()
    h.fail_model(h.before_model(500, 300), 4001, 0)
    assert h.block.source == "limit" and h.block.is_policy_block
    assert h.event is not None and h.event.rule_id == "LIM-TOKEN-01"


def test_actual_usage_over_limit_is_a_real_violation():
    h = started()
    with pytest.raises(HarnessBlocked) as err:
        h.after_model(h.before_model(500, 300), 3900, 200)
    assert err.value.block.source == "limit" and h.event.rule_id == "LIM-TOKEN-01"
    assert h.limits.block_cause == "limit_exceeded"


def test_reservation_over_limit_is_a_real_violation_and_model_is_not_called():
    h = started()
    with pytest.raises(HarnessBlocked) as err:
        h.before_model(3800, 300)
    assert err.value.block.is_policy_block and h.event.rule_id == "LIM-TOKEN-01"
    assert h.limits.llm_calls == 0


def test_first_cause_is_kept_and_not_double_counted():
    h = started()
    with pytest.raises(HarnessBlocked):
        h.after_model(h.before_model(500, 300), None, 40)
    with pytest.raises(HarnessBlocked):
        h.before_model(5000, 5000)  # 나중의 한도 초과가 원인을 바꾸지 않는다
    assert h.block.source == USAGE_UNKNOWN and h.event is None
    assert (h.limits.input_tokens, h.limits.output_tokens, h.limits.llm_calls) == (0, 40, 1)


def test_guard_reply_without_usage_is_not_a_violation():
    meter = GuardMeter(lambda p: 100)
    h = hooks(semantic_checker=llm_semantic_checker(meter.wrap(FakeAux('{"safe": true}', usage=(None, None)), "safety")))
    meter.bind(h)
    h.check_input("질문")
    h.before_step()
    h.after_model(h.before_model(500, 300), 300, 100)
    with pytest.raises(HarnessBlocked) as err:
        h.check_output("S3는 객체 스토리지입니다.")
    assert err.value.block.source == USAGE_UNKNOWN and h.event is None


def test_tutor_result_without_usage_has_no_event():
    chunk = {
        "chunk_id": make_chunk_id("doc-s3", 1, 1), "unit_id": "saa-u1", "doc_id": "doc-s3", "doc_version": 1,
        "chunk_no": 1, "title": "S3", "text": "S3는 객체 스토리지 서비스다.", "score": 0.0,
    }
    deps = TutorDeps(FakeRetriever([chunk]), FakeLLM(usage=(None, None)), hooks_factory=lambda c: hooks())
    result = run_tutor(TutorRequest("S3 객체 스토리지가 뭐예요?", ctx()), deps)
    assert result.status == "blocked" and result.answer is None
    assert result.block.source == USAGE_UNKNOWN and result.event is None  # 라우터가 저장할 위반 이벤트가 없다


# ---------- 측정 집계 ----------


def finished(request_id, answer_usage, guard_usage=(250, 10), limit=8000):
    meter = GuardMeter(lambda p: 100)
    h = hooks(limit=limit, request_id=request_id,
              semantic_checker=llm_semantic_checker(meter.wrap(FakeAux('{"safe": true}', usage=guard_usage), "safety")))
    meter.bind(h)
    h.check_input("질문")
    h.before_step()
    try:
        h.after_model(h.before_model(500, 300, purpose="answer"), *answer_usage)
        h.check_output("S3는 객체 스토리지입니다.")
    except HarnessBlocked:
        pass
    return sample_from_hooks(h)


def test_sample_records_purpose_and_outcome():
    sample = finished("req_a", (300, 100))
    assert sample.outcome == "completed" and sample.token_limit == 8000
    assert [(c.purpose, c.input_tokens, c.output_tokens) for c in sample.calls] == [("answer", 300, 100), ("safety", 250, 10)]
    assert sample.total_tokens == 660


def test_summary_reports_max_mean_p95_and_separate_rates():
    samples = [finished(f"req_{i}", (300 + i * 100, 100)) for i in range(20)]
    samples.append(finished("req_unknown", (None, 100)))
    samples.append(finished("req_over", (7_000, 1_200)))
    summary = summarize(samples, source="mock", candidate_limits=(4000, 8000))
    assert summary.requests == 22 and summary.known_requests == 21
    assert summary.usage_unknown_rate == pytest.approx(1 / 22)
    assert summary.limit_exceeded_rate == pytest.approx(1 / 22)
    answer = next(p for p in summary.by_purpose if p.purpose == "answer")
    assert answer.calls == 22 and answer.unknown_calls == 1 and answer.input_tokens.max == 7_000
    totals = sorted(s.total_tokens for s in samples if s.total_tokens is not None)
    assert summary.per_request_total.max == totals[-1]
    assert summary.per_request_total.p95 == totals[19]  # nearest-rank: ceil(0.95 × 21) = 20번째
    assert summary.per_request_total.mean == pytest.approx(sum(totals) / 21)
    assert summary.over_candidate[4000] == pytest.approx(1 / 21)


def test_summary_handles_empty_and_rejects_duplicates():
    empty = summarize([], source="mock")
    assert empty.per_request_total.max is None and empty.limit_exceeded_rate is None
    sample = RequestUsageSample("req_x", "tutor", (), 8000, "completed")
    with pytest.raises(ValueError):
        summarize([sample, sample], source="mock")


# ---------- 일일 사용량 확인 실패 ----------


@pytest.mark.parametrize("daily", [DailyUsage(None, 50_000), DailyUsage(1_000, None)])
def test_unknown_daily_usage_blocks_without_violation_event(daily):
    h = HarnessHooks(ctx(), snapshot(), daily_usage=daily, tool_policies=(SEARCH_TOOL_POLICY,), semantic_checker=SAFE)
    with pytest.raises(HarnessBlocked) as err:
        h.check_input("질문")
    assert err.value.block.source == USAGE_UNKNOWN and h.event is None


def test_daily_limit_reached_is_a_real_violation():
    h = HarnessHooks(ctx(), snapshot(), daily_usage=DailyUsage(50_000, 50_000), tool_policies=(SEARCH_TOOL_POLICY,), semantic_checker=SAFE)
    with pytest.raises(HarnessBlocked):
        h.check_input("질문")
    assert h.event is not None and h.event.rule_id == "LIM-USER-01"
