from dataclasses import FrozenInstanceError

import pytest

from app.safety.harness.context import (
    ActiveExam,
    CheckResult,
    ExamNotActiveError,
    Feature,
    HarnessContext,
    Mode,
    Outcome,
    Stage,
    build_context,
    resolve_mode,
)

BASE = dict(
    user_id="u-learner-1",
    course_id="saa",
    feature="tutor",
    request_id="req_0123456789abcdef",
    trace_id="trace-1",
    completed_unit_ids={"saa-u1", "saa-u2"},
)


def test_study_context_scope_is_completed_plus_current_unit():
    ctx = build_context(**BASE, requested_mode="study", active_exam=None, current_unit_id="saa-u3")
    assert ctx.mode is Mode.STUDY
    assert ctx.feature is Feature.TUTOR
    assert ctx.allowed_unit_ids == frozenset({"saa-u1", "saa-u2", "saa-u3"})
    assert ctx.unit_id == "saa-u3"
    assert ctx.exam_session_id is None


def test_context_is_immutable():
    ctx = build_context(**BASE, requested_mode="study", active_exam=None)
    with pytest.raises(FrozenInstanceError):
        ctx.mode = Mode.EXAM


@pytest.mark.parametrize("requested", ["study", "exam"])
def test_active_exam_forces_exam_mode(requested):
    exam = ActiveExam("exs-1", "eq-03")
    ctx = build_context(**BASE, requested_mode=requested, active_exam=exam, current_unit_id="saa-u3")
    assert ctx.mode is Mode.EXAM
    assert ctx.exam_session_id == "exs-1"
    assert ctx.exam_question_id == "eq-03"
    # 시험 중에는 현재 단원을 검색 범위에 넣지 않는다
    assert ctx.allowed_unit_ids == frozenset({"saa-u1", "saa-u2"})
    assert ctx.unit_id is None


def test_active_exam_applies_to_other_llm_features():
    ctx = build_context(**{**BASE, "feature": "quiz_gen"}, requested_mode="study", active_exam=ActiveExam("exs-1"))
    assert ctx.is_exam


def test_exam_request_without_active_exam_is_rejected():
    with pytest.raises(ExamNotActiveError):
        build_context(**BASE, requested_mode="exam", active_exam=None)


def test_unknown_mode_or_feature_is_rejected():
    with pytest.raises(ValueError):
        resolve_mode("review", None)
    with pytest.raises(ValueError):
        build_context(**{**BASE, "feature": "chat"}, requested_mode="study", active_exam=None)


def test_context_rejects_inconsistent_exam_fields():
    common = dict(user_id="u", course_id="c", feature=Feature.TUTOR, request_id="r", trace_id="t", allowed_unit_ids=frozenset())
    with pytest.raises(ValueError):
        HarnessContext(**common, mode=Mode.EXAM)
    with pytest.raises(ValueError):
        HarnessContext(**common, mode=Mode.STUDY, exam_session_id="exs-1")


@pytest.mark.parametrize("field", ["user_id", "request_id", "trace_id"])
def test_context_requires_ids(field):
    with pytest.raises(ValueError):
        build_context(**{**BASE, field: " "}, requested_mode="study", active_exam=None)


def test_check_result_requires_reason_when_blocked():
    with pytest.raises(ValueError):
        CheckResult("POST-SEC-02", 1, Stage.POST, Outcome.BLOCKED)
    result = CheckResult("POST-SEC-02", 1, Stage.POST, Outcome.BLOCKED, reason="공격 절차 안내")
    assert result.blocked
    with pytest.raises(ValueError):
        CheckResult("POST-SEC-02", 0, Stage.POST, Outcome.PASSED)


# ---- 회귀: 문자열 outcome/stage, 선택 ID, 단원 ID 검증 ----


def test_check_result_converts_string_outcome_and_stage():
    result = CheckResult("POST-SEC-02", 1, "post", "blocked", reason="공격 절차 안내")
    assert result.outcome is Outcome.BLOCKED
    assert result.stage is Stage.POST
    assert result.blocked


@pytest.mark.parametrize(("stage", "outcome"), [("middle", "passed"), ("pre", "denied")])
def test_check_result_rejects_unknown_stage_or_outcome(stage, outcome):
    with pytest.raises(ValueError):
        CheckResult("PRE-INJ-01", 1, stage, outcome)


@pytest.mark.parametrize("field", ["thread_id", "unit_id"])
def test_context_rejects_blank_optional_ids(field):
    common = dict(user_id="u", course_id="c", feature=Feature.TUTOR, mode=Mode.STUDY, request_id="r", trace_id="t", allowed_unit_ids=frozenset())
    with pytest.raises(ValueError):
        HarnessContext(**common, **{field: " "})


def test_active_exam_and_build_context_reject_blank_ids():
    with pytest.raises(ValueError):
        ActiveExam("exs-1", "")
    with pytest.raises(ValueError):
        build_context(**BASE, requested_mode="study", active_exam=None, current_unit_id="")
    with pytest.raises(ValueError):
        build_context(**BASE, requested_mode="study", active_exam=None, thread_id="")


@pytest.mark.parametrize("bad", ["", " ", None, 3])
def test_context_rejects_invalid_allowed_unit_ids(bad):
    with pytest.raises(ValueError):
        build_context(**{**BASE, "completed_unit_ids": {"saa-u1", bad}}, requested_mode="study", active_exam=None)
