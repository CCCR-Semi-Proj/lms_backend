"""공통 LLM 호출 모듈(app.ai.llm_calls). 가짜 모델만 쓴다. DB 부분은 test_store의 임시 스키마 고정물을 쓴다."""

from dataclasses import replace
from decimal import Decimal

import pytest

from app.ai import hitl, llm_calls
from app.ai.tutor.ports import AuxReply
from app.safety.harness.context import build_context
from app.safety.harness.limits import RequestLimits
from app.safety.harness.rules import INITIAL_RULE_VERSIONS, RuleId, RuleSnapshot
from tests.harness.test_store import db, schema, usage_setup  # noqa: F401  # 고정물

MODEL = llm_calls.FeatureModel("fp_judge", "fake-judge", 1, Decimal("1"), Decimal("2"))
SYSTEM = llm_calls.CallOwner.system("req_1", "trace_1")
LEARNER = llm_calls.CallOwner.learner("u-learner-1", "req_1", "trace_1")


class FakeAux:
    def __init__(self, text="{}", usage=(100, 20), error=None):
        self.text, self.usage, self.error, self.calls = text, usage, error, []

    def complete(self, *, prompt, max_output_tokens):
        self.calls.append((prompt, max_output_tokens))
        if self.error:
            raise self.error
        return AuxReply(self.text, *self.usage, "fake")


def limits(token_limit=8000):
    rules = {v.rule_id: v for v in INITIAL_RULE_VERSIONS}
    rules[RuleId.LIM_TOKEN_01] = replace(rules[RuleId.LIM_TOKEN_01], threshold_value=token_limit)
    ctx = build_context(user_id="u-learner-1", course_id="saa", feature="fp_judge", requested_mode="study",
                        request_id="req_1", trace_id="trace_1", completed_unit_ids=set(), active_exam=None)
    return RequestLimits(ctx, RuleSnapshot(rules))


def test_system_and_learner_calls_differ_only_in_user_id():
    system = llm_calls.call_model(MODEL, SYSTEM, "prompt", 50, client=FakeAux())
    learner = llm_calls.call_model(MODEL, LEARNER, "prompt", 50, client=FakeAux())
    assert system.usage.user_id is None and SYSTEM.is_system
    assert learner.usage.user_id == "u-learner-1" and not LEARNER.is_system
    assert system.usage.cost_usd == Decimal("0.14")  # (100*1 + 20*2) / 1000
    assert system.usable and system.usage.usage_id != learner.usage.usage_id


def test_unknown_usage_is_not_zero_and_has_no_cost():
    result = llm_calls.call_model(MODEL, SYSTEM, "prompt", 50, client=FakeAux(usage=(None, 20)))
    assert result.usage.input_tokens is None and result.usage.cost_usd is None
    assert not result.usage_known and not result.usable


def test_budget_reserves_then_settles_exactly_once():
    budget = limits()
    result = llm_calls.call_model(MODEL, SYSTEM, "prompt", 50, client=FakeAux(), budget=budget, purpose="fp_judge")
    assert result.usable and budget.open_calls == 0
    assert (budget.input_tokens, budget.output_tokens) == (100, 20)
    assert [(c.purpose, c.status) for c in budget.calls] == [("fp_judge", "settled")]


def test_budget_refusal_happens_before_the_model():
    model = FakeAux()
    with pytest.raises(llm_calls.BudgetRefused) as err:
        llm_calls.call_model(MODEL, SYSTEM, "prompt", 50, client=model, budget=limits(token_limit=10))
    assert model.calls == [] and err.value.cause == "limit_exceeded"


def test_usage_unknown_stops_further_calls_without_a_limit_violation():
    budget = limits()
    first = llm_calls.call_model(MODEL, SYSTEM, "prompt", 50, client=FakeAux(usage=(None, None)), budget=budget)
    assert first.budget_cause == "usage_unknown" and not first.usable
    with pytest.raises(llm_calls.BudgetRefused) as err:
        llm_calls.call_model(MODEL, SYSTEM, "prompt", 50, client=FakeAux(), budget=budget)
    assert err.value.cause == "usage_unknown"


def test_reply_over_the_limit_is_marked_unusable():
    budget = limits(token_limit=200)
    result = llm_calls.call_model(MODEL, SYSTEM, "p", 20, client=FakeAux(usage=(300, 20)), budget=budget)
    assert result.usage_known and result.budget_cause == "limit_exceeded" and not result.usable


@pytest.mark.parametrize("model", [FakeAux(error=TimeoutError("secret provider detail")), FakeAux(usage=(-1, 20)),
                                   FakeAux(usage=(True, 20))])
def test_provider_errors_release_the_reservation_and_hide_details(model):
    budget = limits()
    with pytest.raises(llm_calls.ProviderError) as err:
        llm_calls.call_model(MODEL, SYSTEM, "prompt", 50, client=model, budget=budget)
    assert "secret" not in str(err.value) and budget.open_calls == 0
    assert [c.status for c in budget.calls] == ["failed"]


def test_bad_arguments_are_rejected_before_any_call():
    model = FakeAux()
    for prompt, max_out in (("", 10), ("p", 0), ("p", True)):
        with pytest.raises(ValueError):
            llm_calls.call_model(MODEL, SYSTEM, prompt, max_out, client=model)
    assert model.calls == []
    with pytest.raises(ValueError):
        llm_calls.CallOwner(" ")


# ---------- DB ----------


def test_feature_model_lookup_and_missing_model(db):
    usage_setup(db)
    assert llm_calls.load_feature_model(db, "fp_judge") is None
    with pytest.raises(llm_calls.ModelNotConfigured):
        llm_calls.require_feature_model(db, "fp_judge")
    model = llm_calls.require_feature_model(db, "tutor")
    assert (model.model_id, model.config_version) == ("test-model", 1)
    assert hitl.feature_model(db, "tutor") == model.as_row()  # 이의신청이 쓰는 기존 모양 유지


def test_usage_is_recorded_once_even_if_record_is_called_twice(db):
    usage_setup(db)
    model = llm_calls.require_feature_model(db, "tutor")
    result = llm_calls.call_model(model, SYSTEM, "prompt", 50, client=FakeAux())
    assert result.record(db) is True and result.record(db) is False
    assert llm_calls.record_usage(db, result.usage) is False  # 같은 usage_id는 DB에서도 한 번만
    rows = db.execute("SELECT user_id, feature, input_tokens, output_tokens FROM llm_usage").fetchall()
    assert rows == [(None, "tutor", 100, 20)]


def test_unknown_usage_is_recorded_as_null_not_estimated(db):
    usage_setup(db)
    model = llm_calls.require_feature_model(db, "tutor")
    llm_calls.call_model(model, LEARNER, "prompt", 50, client=FakeAux(usage=(None, None))).record(db)
    assert db.execute("SELECT input_tokens, output_tokens, cost_usd FROM llm_usage").fetchone() == (None, None, None)
