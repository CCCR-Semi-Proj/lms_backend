"""사용량 NULL 기록의 일일 집계(LIM-USER-01). 0으로 세지 않고, 기록 시각에 유효했던 LIM-TOKEN-01 상한으로 보수적으로 추정한다.

DB 부분은 test_store와 같은 임시 스키마 고정물을 쓴다. Hook 부분은 가짜 값만 쓴다.
"""

from datetime import timedelta

import pytest

from app.safety.harness.hooks import USAGE_UNKNOWN, DailyUsage, HarnessBlocked
from app.safety.harness.store import load_daily_usage, seed_initial_rules
from tests.harness.test_hooks import hooks
from tests.harness.test_store import (  # noqa: F401  # 고정물
    DAY_END, DAY_START, NOW, add_usage, db, insert_version, schema, usage_setup,
)


SEEDED = DAY_START - timedelta(days=1)  # 규칙은 사용 기록보다 먼저 있었다


def daily(db):
    return load_daily_usage(db, "u-learner-1", day_start=DAY_START, day_end=DAY_END)


def seeded(db):
    usage_setup(db)
    seed_initial_rules(db, now=SEEDED, request_id="req_seed")


def token_rule(db, version, *, at, value=8000, enabled=True):
    insert_version(db, "LIM-TOKEN-01", version, stage="limit", enabled=enabled, value=value, label="토큰 상한",
                   updated_at=at)


def test_null_usage_counts_as_the_request_token_limit_not_zero(db):
    seeded(db)
    add_usage(db, "u-learner-1", DAY_START + timedelta(hours=1), 100, 50)
    add_usage(db, "u-learner-1", DAY_START + timedelta(hours=2), None, None)
    assert daily(db) == DailyUsage(150 + 8000, 50_000, estimated_tokens=8000, unknown_calls=1)
    # llm_usage에는 추정값을 쓰지 않는다
    assert db.execute("SELECT count(*) FROM llm_usage WHERE input_tokens IS NULL").fetchone()[0] == 1
    assert db.execute("SELECT count(*) FROM llm_usage WHERE cost_usd IS NOT NULL").fetchone()[0] == 0


def test_partially_known_usage_keeps_the_larger_of_known_and_bound(db):
    seeded(db)
    add_usage(db, "u-learner-1", DAY_START + timedelta(hours=1), 9000, None)
    add_usage(db, "u-learner-1", DAY_START + timedelta(hours=2), None, 30)
    assert daily(db) == DailyUsage(9000 + 8000, 50_000, estimated_tokens=17_000) and daily(db).unknown_calls == 2


def test_each_null_record_uses_the_rule_version_valid_when_it_was_recorded(db):
    seeded(db)
    token_rule(db, 2, at=DAY_START + timedelta(hours=3), value=6000)
    add_usage(db, "u-learner-1", DAY_START + timedelta(hours=1), None, None)  # v1(8000) 시절
    add_usage(db, "u-learner-1", DAY_START + timedelta(hours=4), None, None)  # v2(6000) 시절
    assert daily(db).used_tokens_today == 8000 + 6000


def test_a_later_rule_change_does_not_change_past_estimates(db):
    seeded(db)
    add_usage(db, "u-learner-1", DAY_START + timedelta(hours=1), None, None)
    before = daily(db)
    token_rule(db, 2, at=DAY_START + timedelta(hours=5), value=20_000)  # 나중에 상한을 올림
    token_rule(db, 3, at=DAY_START + timedelta(hours=6), enabled=False)  # 그 뒤 끔
    assert daily(db) == before == DailyUsage(8000, 50_000, estimated_tokens=8000, unknown_calls=1)


def test_rule_disabled_at_record_time_leaves_usage_unknown_even_if_enabled_now(db):
    seeded(db)
    token_rule(db, 2, at=DAY_START + timedelta(hours=1), enabled=False)
    add_usage(db, "u-learner-1", DAY_START + timedelta(hours=2), None, None)
    token_rule(db, 3, at=DAY_START + timedelta(hours=3))
    assert daily(db) == DailyUsage(None, 50_000) and daily(db).unknown_calls == 1


def test_record_before_any_rule_version_has_no_basis_and_is_unknown(db):
    usage_setup(db)
    add_usage(db, "u-learner-1", DAY_START + timedelta(hours=1), None, None)
    seed_initial_rules(db, now=DAY_START + timedelta(hours=2), request_id="req_seed")
    assert daily(db).used_tokens_today is None


def test_known_rows_are_not_affected_by_rule_versions(db):
    usage_setup(db)
    add_usage(db, "u-learner-1", DAY_START + timedelta(hours=1), 100, 50)  # 규칙이 없어도 실측은 그대로
    assert daily(db) == DailyUsage(150, 50_000)


def test_system_calls_are_not_in_the_learner_quota(db):
    seeded(db)
    db.execute(
        "INSERT INTO llm_usage (usage_id, user_id, model_id, feature, config_version, request_id, trace_id,"
        " input_tokens, output_tokens, latency_ms, created_at)"
        " VALUES ('use-sys', NULL, 'test-model', 'tutor', 1, 'req_s', 'tr_s', NULL, NULL, 10, %s)",
        (DAY_START + timedelta(hours=1),),
    )
    assert daily(db) == DailyUsage(0, 50_000)


# ---------- Hook ----------


def test_estimate_pushing_over_the_limit_blocks_without_a_violation_event():
    # 실측 1,000 + 추정 8,000 = 9,000. 이번 요청 예약(4,000)을 더하면 상한 10,000을 넘지만, 실측만으로는 넘지 않는다
    h = hooks(daily_usage=DailyUsage(9_000, 10_000, estimated_tokens=8_000, unknown_calls=1))
    with pytest.raises(HarnessBlocked) as err:
        h.check_input("질문")
    assert err.value.block.source == USAGE_UNKNOWN and h.event is None


def test_measured_usage_over_the_limit_is_a_real_violation():
    h = hooks(daily_usage=DailyUsage(17_000, 10_000, estimated_tokens=8_000, unknown_calls=1))
    with pytest.raises(HarnessBlocked):
        h.check_input("질문")
    assert h.event is not None and h.event.rule_id == "LIM-USER-01"


def test_estimate_within_the_limit_passes():
    h = hooks(daily_usage=DailyUsage(9_000, 50_000, estimated_tokens=8_000, unknown_calls=1))
    assert h.check_input("질문") == "질문"
