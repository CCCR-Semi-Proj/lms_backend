from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from app.safety.harness.context import Stage
from app.safety.harness.rules import (
    INITIAL_RULE_VERSIONS,
    MANDATORY_RULES,
    MandatoryRuleError,
    RuleConfigError,
    RuleId,
    RuleSnapshot,
    RuleVersion,
    next_version,
)

NOW = datetime(2026, 12, 21, tzinfo=UTC)
INITIAL = {v.rule_id: v for v in INITIAL_RULE_VERSIONS}


def test_initial_rules_cover_every_rule_with_spec_values():
    snapshot = RuleSnapshot.from_versions(INITIAL_RULE_VERSIONS)
    assert set(snapshot.rules) == set(RuleId)
    assert snapshot.threshold(RuleId.PRE_INJ_01) == 0.8
    assert snapshot.threshold("LIM-STEP-01") == 8
    assert snapshot.threshold("LIM-TOKEN-01") == 4000
    assert snapshot.get("POST-EXAM-01").stage is Stage.POST
    assert all(snapshot.is_enabled(rule_id) for rule_id in RuleId)


@pytest.mark.parametrize("rule_id", sorted(MANDATORY_RULES))
def test_mandatory_rule_cannot_be_disabled(rule_id):
    with pytest.raises(MandatoryRuleError):
        next_version(INITIAL[rule_id], enabled=False, updated_by="u-admin-1", updated_at=NOW)
    with pytest.raises(MandatoryRuleError):
        replace(INITIAL[rule_id], enabled=False)


def test_optional_rule_can_be_disabled_as_new_version():
    current = INITIAL[RuleId.POST_SEC_02]
    changed = next_version(current, enabled=False, updated_by="u-admin-1", updated_at=NOW)
    assert (changed.version, changed.enabled, changed.updated_by) == (2, False, "u-admin-1")
    assert (current.version, current.enabled) == (1, True)


def test_snapshot_is_fixed_for_the_request():
    versions = list(INITIAL_RULE_VERSIONS)
    snapshot = RuleSnapshot.from_versions(versions)
    changed = next_version(INITIAL[RuleId.PRE_INJ_01], threshold_value=0.9, updated_by="u-admin-1", updated_at=NOW)
    versions[1] = changed
    assert snapshot.get(RuleId.PRE_INJ_01).version == 1
    assert snapshot.threshold(RuleId.PRE_INJ_01) == 0.8
    with pytest.raises(TypeError):
        snapshot.rules[RuleId.PRE_INJ_01] = changed
    with pytest.raises(FrozenInstanceError):
        snapshot.get(RuleId.PRE_INJ_01).threshold_value = 0.1


def test_snapshot_requires_every_rule_once():
    with pytest.raises(RuleConfigError, match="missing"):
        RuleSnapshot.from_versions(INITIAL_RULE_VERSIONS[:-1])
    with pytest.raises(RuleConfigError, match="duplicate"):
        RuleSnapshot.from_versions(INITIAL_RULE_VERSIONS + (INITIAL_RULE_VERSIONS[0],))


@pytest.mark.parametrize(
    ("rule_id", "value"),
    [
        (RuleId.PRE_INJ_01, 0),
        (RuleId.PRE_INJ_01, 1.5),
        (RuleId.PRE_INJ_01, True),
        (RuleId.PRE_INJ_01, "0.8"),
        (RuleId.LIM_STEP_01, 0),
        (RuleId.LIM_STEP_01, 2.5),
        (RuleId.LIM_TOKEN_01, -1),
    ],
)
def test_invalid_threshold_is_rejected(rule_id, value):
    with pytest.raises(RuleConfigError):
        next_version(INITIAL[rule_id], threshold_value=value, updated_by="u-admin-1", updated_at=NOW)


def test_threshold_on_rule_without_threshold_is_rejected():
    with pytest.raises(RuleConfigError):
        next_version(INITIAL[RuleId.POST_SEC_02], threshold_value=0.5, updated_by="u-admin-1", updated_at=NOW)


@pytest.mark.parametrize(
    "changes",
    [
        {"rule_id": "POST-XYZ-99"},
        {"stage": "pre"},
        {"version": 0},
        {"name": " "},
        {"enabled": "yes"},
        {"threshold_label": None},
    ],
)
def test_invalid_rule_version_fields_are_rejected(changes):
    with pytest.raises(RuleConfigError):
        replace(INITIAL[RuleId.LIM_TOKEN_01], **changes)


def test_rule_version_matches_db_columns():
    row = {
        "rule_id": "PRE-INJ-01", "version": 2, "stage": "pre", "name": "프롬프트 인젝션 탐지",
        "description": "…", "enabled": True, "threshold_value": 0.85, "threshold_label": "탐지 점수 기준",
        "updated_at": NOW, "updated_by": "u-admin-1",
    }
    version = RuleVersion(**row)
    assert version.rule_id is RuleId.PRE_INJ_01
    assert version.stage is Stage.PRE


# ---- 회귀: 직접 생성한 스냅샷, Decimal, 유한하지 않은 기준값 ----


def test_direct_snapshot_copies_and_validates_mapping():
    source = dict(INITIAL)
    snapshot = RuleSnapshot(source)
    source[RuleId.PRE_INJ_01] = next_version(INITIAL[RuleId.PRE_INJ_01], threshold_value=0.9, updated_by="u-admin-1", updated_at=NOW)
    del source[RuleId.POST_SAFE_01]
    assert snapshot.threshold(RuleId.PRE_INJ_01) == 0.8
    assert RuleId.POST_SAFE_01 in snapshot.rules
    with pytest.raises(TypeError):
        snapshot.rules[RuleId.PRE_INJ_01] = INITIAL[RuleId.PRE_INJ_01]


def test_direct_snapshot_rejects_invalid_mapping():
    partial = dict(INITIAL)
    del partial[RuleId.LIM_USER_01]
    with pytest.raises(RuleConfigError, match="missing"):
        RuleSnapshot(partial)
    swapped = {**INITIAL, RuleId.PRE_PII_01: INITIAL[RuleId.POST_EXAM_01]}
    with pytest.raises(RuleConfigError, match="key"):
        RuleSnapshot(swapped)
    with pytest.raises(RuleConfigError):
        RuleSnapshot({**INITIAL, RuleId.POST_SEC_02: "enabled"})
    with pytest.raises(RuleConfigError):
        RuleSnapshot(list(INITIAL_RULE_VERSIONS))


@pytest.mark.parametrize(
    ("rule_id", "value", "expected", "expected_type"),
    [
        (RuleId.PRE_INJ_01, Decimal("0.80"), 0.8, float),
        (RuleId.PRE_INJ_01, Decimal("1"), 1.0, float),
        (RuleId.LIM_STEP_01, Decimal("8"), 8, int),
        (RuleId.LIM_TOKEN_01, Decimal("4000.0"), 4000, int),
        (RuleId.LIM_TOKEN_01, 4000.0, 4000, int),
    ],
)
def test_decimal_threshold_is_normalized(rule_id, value, expected, expected_type):
    version = replace(INITIAL[rule_id], threshold_value=value)
    assert version.threshold_value == expected
    assert type(version.threshold_value) is expected_type


@pytest.mark.parametrize(
    ("rule_id", "value"),
    [
        (RuleId.PRE_INJ_01, Decimal("1.01")),
        (RuleId.PRE_INJ_01, Decimal("0")),
        (RuleId.LIM_STEP_01, Decimal("8.5")),
        (RuleId.LIM_TOKEN_01, Decimal("0")),
    ],
)
def test_decimal_threshold_keeps_constraints(rule_id, value):
    with pytest.raises(RuleConfigError):
        replace(INITIAL[rule_id], threshold_value=value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity")])
@pytest.mark.parametrize("rule_id", [RuleId.PRE_INJ_01, RuleId.LIM_STEP_01, RuleId.LIM_TOKEN_01])
def test_non_finite_threshold_is_rejected(rule_id, value):
    with pytest.raises(RuleConfigError, match="finite"):
        replace(INITIAL[rule_id], threshold_value=value)
