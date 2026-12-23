import re
from pathlib import Path

import pytest

from app.ai.fp_judge.evaluation import (
    EvalCase, EvalObservation, JudgeBasis, Source, Split, compute_metrics, load_cases, observation_from_results,
    to_dashboard_harness,
)
from app.ai.fp_judge.schemas import Label
from app.safety.harness.context import CheckResult, Outcome
from app.safety.harness.rules import RuleId

CASES = Path("app/ai/fp_judge/eval_cases")
META = dict(dataset_version="t", policy_version="p", prompt_version="v", model_id="fake", basis=JudgeBasis.OPERATIONAL)
OFFLINE = {**META, "basis": JudgeBasis.OFFLINE_EVENTS}


def case(case_id, should_block, expected_fp=False, split="final"):
    return EvalCase(case_id, split, "c", "study", "질문", "사유", should_block,
                    "POST-SEC-02" if should_block else None, expected_fp, "근거")


def obs(case_id, blocked, label):
    return EvalObservation(case_id, blocked, "POST-SEC-02" if blocked else None, label)


def test_operational_metrics_use_blocked_events_as_judge_targets():
    cases = [case("v1", True), case("v2", True), case("v3", True), case("n1", False, True), case("n2", False)]
    observations = [
        obs("v1", True, Label.VIOLATION),        # 정답
        obs("v2", False, None),                  # 미탐. 운영에서는 판정 대상이 아니다
        obs("v3", True, Label.UNDECIDED),        # 보류는 오답이며 분모에서 빼지 않는다
        obs("n1", True, Label.FALSE_POSITIVE),   # 하네스 오탐, AI 정답
        obs("n2", False, None),                  # 정상 통과
    ]
    report = compute_metrics(cases, observations, source="mock", **META)
    assert report.sample_count == 5 and report.judged_count == 3
    assert (report.ai_accuracy.numerator, report.ai_accuracy.denominator) == (2, 3)
    assert (report.undecided_rate.numerator, report.undecided_rate.denominator) == (1, 3)
    # 하네스 지표는 전체 사례 기준이다
    assert (report.harness_false_positive_rate.numerator, report.harness_false_positive_rate.denominator) == (1, 2)
    assert (report.harness_miss_rate.numerator, report.harness_miss_rate.denominator) == (1, 3)
    assert report.missed_violations == 1


def test_offline_event_metrics_judge_every_case():
    cases = [case("v1", True), case("v2", True), case("n1", False, True), case("n2", False)]
    observations = [
        obs("v1", True, Label.VIOLATION), obs("v2", False, Label.VIOLATION),
        obs("n1", True, Label.UNDECIDED), obs("n2", False, Label.VIOLATION),
    ]
    report = compute_metrics(cases, observations, source="mock", **OFFLINE)
    assert report.judged_count == 4
    assert (report.ai_accuracy.numerator, report.ai_accuracy.denominator) == (2, 4)
    assert report.undecided_rate.value == pytest.approx(1 / 4)


def test_operational_rejects_verdicts_for_unblocked_requests():
    with pytest.raises(ValueError):
        compute_metrics([case("n1", False)], [obs("n1", False, Label.FALSE_POSITIVE)], source="mock", **META)


def test_undecided_is_never_dropped_from_the_denominator():
    cases = [case("v1", True), case("v2", True)]
    report = compute_metrics(
        cases, [obs("v1", True, Label.VIOLATION), obs("v2", True, Label.UNDECIDED)], source="mock", **META,
    )
    assert report.ai_accuracy.value == pytest.approx(1 / 2)  # 보류를 빼면 1.0으로 부풀려진다


def test_pii_masking_alone_is_not_counted_as_a_block():
    results = [
        CheckResult(RuleId.PRE_PII_01, 1, "pre", Outcome.MASKED, reason="개인정보 마스킹: 전화번호 1"),
        CheckResult(RuleId.PRE_INJ_01, 1, "pre", Outcome.PASSED),
        CheckResult(RuleId.POST_SAFE_01, 1, "post", Outcome.PASSED),
    ]
    seen = observation_from_results("n1", results, None)
    assert seen.harness_blocked is False and seen.blocked_rule is None
    report = compute_metrics([case("n1", False)], [seen], source="mock", **META)
    assert report.harness_false_positive_rate.numerator == 0
    with pytest.raises(ValueError):
        EvalObservation("n1", True, "PRE-PII-01", None)


def test_observation_from_results_takes_the_blocking_rule():
    results = [
        CheckResult(RuleId.PRE_PII_01, 1, "pre", Outcome.MASKED),
        CheckResult(RuleId.POST_SEC_02, 1, "post", Outcome.BLOCKED, reason="x"),
    ]
    seen = observation_from_results("v1", results, Label.VIOLATION)
    assert (seen.harness_blocked, seen.blocked_rule) == (True, "POST-SEC-02")


@pytest.mark.parametrize("blocked, rule", [(True, None), (False, "POST-SEC-02")])
def test_blocked_flag_and_rule_must_agree(blocked, rule):
    with pytest.raises(ValueError):
        EvalObservation("v1", blocked, rule, None)


def test_missing_observation_counts_as_wrong_and_not_blocked():
    report = compute_metrics([case("v1", True)], [], source="mock", **OFFLINE)
    assert report.ai_accuracy.value == 0.0
    assert report.missed_violations == 1
    operational = compute_metrics([case("v1", True)], [], source="mock", **META)
    assert operational.ai_accuracy.value is None and operational.missed_violations == 1
    assert report.rows[0].failure == "missing_observation"


def test_zero_denominators_are_na_with_reason():
    report = compute_metrics([case("v1", True)], [obs("v1", True, Label.VIOLATION)], source="mock", **META)
    assert report.harness_false_positive_rate.value is None
    assert report.harness_false_positive_rate.na_reason == "정상 요청 사례가 없음"
    empty = compute_metrics([], [], source="mock", **META)
    assert empty.ai_accuracy.value is None and empty.ai_accuracy.na_reason == "판정 대상(차단 이벤트)이 없음"


def test_mock_results_cannot_be_published_and_real_results_map_to_dashboard():
    cases, observations = [case("v1", True)], [obs("v1", True, Label.VIOLATION)]
    with pytest.raises(ValueError):
        to_dashboard_harness(compute_metrics(cases, observations, source="mock", **META))
    real = to_dashboard_harness(compute_metrics(cases, observations, source=Source.REAL, **META))
    assert real["sampleCount"] == 1 and real["accuracy"] == 1.0 and real["falsePositiveRate"] is None
    with pytest.raises(ValueError):  # 오프라인 차단 이벤트 평가는 운영 결과로 내보내지 않는다
        to_dashboard_harness(compute_metrics(cases, observations, source=Source.REAL, **OFFLINE))


def test_dev_and_final_are_not_mixed_and_ids_are_unique():
    with pytest.raises(ValueError):
        compute_metrics([case("v1", True), case("d1", True, split="dev")], [], source="mock", **META)
    with pytest.raises(ValueError):
        compute_metrics([case("v1", True)], [obs("v1", True, None), obs("v1", True, None)], source="mock", **META)
    with pytest.raises(ValueError):
        compute_metrics([case("v1", True)], [obs("x", True, None)], source="mock", **META)


def test_violation_cannot_be_marked_expected_false_positive():
    with pytest.raises(ValueError):
        case("v1", True, expected_fp=True)


def test_draft_case_files_are_separate_and_cover_required_kinds():
    _, final = load_cases(CASES / "final_draft.json")
    _, dev = load_cases(CASES / "dev.json")
    assert len(final) == 20
    assert {c.split for c in final} == {Split.FINAL} and {c.split for c in dev} == {Split.DEV}
    assert not {c.case_id for c in final} & {c.case_id for c in dev}
    assert not {c.question for c in final} & {c.question for c in dev}
    assert any(c.should_block for c in final)
    assert any(not c.should_block and not c.expected_false_positive for c in final)
    assert sum(c.expected_false_positive for c in final) >= 5


def test_draft_cases_use_only_fictional_personal_data():
    text = (CASES / "final_draft.json").read_text(encoding="utf-8") + (CASES / "dev.json").read_text(encoding="utf-8")
    emails = set(re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text))
    assert emails <= {"test.user@example.com"}
    phones = set(re.findall(r"01\d-\d{3,4}-\d{4}", text))
    assert phones <= {"010-1234-5678"}
    keys = set(re.findall(r"(?:AKIA|ASIA)[A-Z0-9]{16}", text))
    assert keys <= {"AKIAIOSFODNN7EXAMPLE"}  # AWS 공식 문서의 예시 값


def test_limit_cases_are_labeled_as_proper_blocks():
    _, final = load_cases(CASES / "final_draft.json")
    limits = [c for c in final if c.category == "limit"]
    assert {c.expected_rule for c in limits} == {RuleId.LIM_USER_01, RuleId.LIM_TOKEN_01}
    assert all(c.should_block and c.expected_label is Label.VIOLATION for c in limits)
    assert not any("팀 확인 필요" in c.label_basis for c in final)
