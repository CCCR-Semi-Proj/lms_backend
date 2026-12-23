"""하네스 DB 연동: 규칙 스냅샷 조회, 초기 규칙 등록, 일일 사용량 조회, 차단 이벤트 저장.

- 연결은 호출자가 넘긴다. search_path(lms_mvp)도 호출자가 설정한다(app.backend.auth.accounts.get_auth_db).
- 이 모듈은 commit·rollback하지 않는다. 트랜잭션은 호출자가 관리한다.
- 조회 실패나 잘못된 설정은 예외로 올린다. 코드 기본값으로 대체하지 않는다.
- 예외 메시지에 원문, 답변, 개인정보, 시험 정답을 넣지 않는다.
"""

import json
import uuid
from datetime import datetime

from psycopg import Connection
from psycopg.rows import dict_row

from app.safety.harness.hooks import DailyUsage, HarnessEvent
from app.safety.harness.rules import INITIAL_RULE_VERSIONS, RuleId, RuleSnapshot, RuleVersion

_RULE_COLUMNS = "rule_id, version, stage, name, description, enabled, threshold_value, threshold_label, updated_at, updated_by"
_EVENT_COLUMNS = (
    "event_id", "feature", "user_id", "thread_id", "turn_id", "rule_id", "rule_version",
    "outcome", "reason", "created_at", "request_id", "trace_id",
)
# 같은 스키마에서 초기 등록을 한 번에 하나만 실행하기 위한 트랜잭션 잠금 키
_SEED_LOCK = "lms.harness.seed_rules"


class EventConflictError(Exception):
    """같은 event_id로 내용이 다른 이벤트가 이미 저장되어 있음."""


def _require_aware(name: str, value: object) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    return value


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


# ---------- 규칙 ----------


def load_rule_snapshot(db: Connection) -> RuleSnapshot:
    """규칙별 최신 버전을 읽어 요청 단위 스냅샷으로 고정한다.

    알려진 규칙 ID만 읽는다. 하나라도 없거나 값이 잘못되면 RuleConfigError(MandatoryRuleError 포함)를 올린다.
    numeric 기준값은 RuleVersion이 검증한다. 정수 제한값에 소수가 있으면 절삭하지 않고 거부한다.
    """
    with db.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(
            f"""
            SELECT DISTINCT ON (rule_id) {_RULE_COLUMNS}
            FROM harness_rule_versions
            WHERE rule_id = ANY(%s)
            ORDER BY rule_id, version DESC
            """,
            ([r.value for r in RuleId],),
        ).fetchall()
    return RuleSnapshot.from_versions(RuleVersion(**row) for row in rows)


def seed_initial_rules(db: Connection, *, now: datetime, request_id: str) -> list[str]:
    """버전이 하나도 없는 규칙에만 초기 버전 1을 넣는다. 넣은 rule_id 목록을 돌려준다.

    기존 규칙과 운영 버전은 건드리지 않는다. 트랜잭션 잠금으로 동시 실행을 한 번에 하나로 줄 세워
    중복 등록과 감사 로그 불일치를 막는다. 실제로 넣은 규칙이 있을 때만 같은 트랜잭션에 config.seed 감사를 남긴다.
    """
    _require_aware("now", now)
    _require_text("request_id", request_id)
    db.execute("SELECT pg_advisory_xact_lock(hashtext(current_schema() || ':' || %s))", (_SEED_LOCK,))
    inserted: list[str] = []
    for rule in INITIAL_RULE_VERSIONS:
        db.execute("INSERT INTO harness_rules (rule_id) VALUES (%s) ON CONFLICT DO NOTHING", (rule.rule_id.value,))
        row = db.execute(
            """
            INSERT INTO harness_rule_versions
                (rule_id, version, stage, name, description, enabled, threshold_value, threshold_label, updated_at, updated_by)
            SELECT %s, 1, %s, %s, %s, %s, %s, %s, %s, NULL
            WHERE NOT EXISTS (SELECT 1 FROM harness_rule_versions WHERE rule_id = %s)
            ON CONFLICT DO NOTHING
            RETURNING rule_id
            """,
            (
                rule.rule_id.value, rule.stage.value, rule.name, rule.description, rule.enabled,
                rule.threshold_value, rule.threshold_label, now, rule.rule_id.value,
            ),
        ).fetchone()
        if row is not None:
            inserted.append(rule.rule_id.value)
    if inserted:
        db.execute(
            """
            INSERT INTO audit_logs
                (audit_id, actor_user_id, actor_name, actor_role, action, target_type, after_data, request_id, created_at)
            VALUES (%s, NULL, 'system', 'system', 'config.seed', 'harness_rule', %s::jsonb, %s, %s)
            """,
            (
                f"aud-{uuid.uuid4().hex}",
                json.dumps({"rules": [{"ruleId": r, "version": 1} for r in inserted]}),
                request_id,
                now,
            ),
        )
    return inserted


# ---------- 일일 사용량 ----------


def load_daily_usage(db: Connection, user_id: str, *, day_start: datetime, day_end: datetime) -> DailyUsage:
    """[day_start, day_end) 동안의 학습자 토큰 사용량과 최신 학습자별 일일 상한.

    - 사용 기록이 없으면 used_tokens_today=0
    - 토큰이 NULL인 기록(공급자가 사용량을 주지 않은 호출)은 0으로 세지 않는다. 그 기록이 남은 시각(created_at)에
      유효했던 LIM-TOKEN-01 버전(updated_at <= created_at 중 가장 높은 버전)의 요청당 상한으로 보수적으로 추정해
      더하고 estimated_tokens에 따로 밝힌다. 나중에 관리자가 규칙을 바꿔도 과거 기록의 추정량은 바뀌지 않는다.
      일부 토큰만 알면 아는 값과 추정 상한 중 큰 쪽을 쓴다.
    - 추정값은 DB에 쓰지 않는다(llm_usage의 토큰·비용은 NULL 그대로). 실제 토큰 상한을 보장하는 값이 아니다.
    - 그 시각에 유효한 버전이 없거나, 꺼져 있었거나, 기준값이 없으면 추정 근거가 없으므로
      used_tokens_today=None(확인 불가)
    - MODEL_CONFIGS가 비어 있으면 daily_limit=None
    호출 시점의 기록을 읽을 뿐 원자적 예약이 아니다. 동시 요청은 각각 같은 값을 볼 수 있다.

    한계: 요청은 시작할 때 읽은 규칙 버전으로 예약하므로, 요청 도중 규칙이 바뀌면 기록 시각의 버전과 다를 수 있다
    (도중에 상한을 낮췄다면 추정이 실제 예약 상한보다 작다). 입력 토큰은 추정으로 예약하므로 실제 사용량이
    상한을 넘을 수 있고, 요청 예산에 들어가지 않는 호출(검사기 등)과 기록되지 않는 실패 호출은 이 추정의 근거 밖이다.
    """
    _require_text("user_id", user_id)
    start = _require_aware("day_start", day_start)
    end = _require_aware("day_end", day_end)
    if start >= end:
        raise ValueError("day_start must be before day_end")
    with db.cursor(row_factory=dict_row) as cur:
        config = cur.execute(
            "SELECT per_learner_daily_token_limit FROM model_configs ORDER BY config_version DESC LIMIT 1"
        ).fetchone()
        usage = cur.execute(
            """
            SELECT count(*) FILTER (WHERE unknown) AS unknown,
                   count(*) FILTER (WHERE unknown AND bound IS NULL) AS unbounded,
                   COALESCE(sum(input_tokens + output_tokens) FILTER (WHERE NOT unknown), 0) AS known,
                   COALESCE(sum(GREATEST(COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0), bound))
                       FILTER (WHERE unknown AND bound IS NOT NULL), 0) AS estimated
            FROM (
                SELECT u.input_tokens, u.output_tokens,
                    (u.input_tokens IS NULL OR u.output_tokens IS NULL) AS unknown,
                    CASE WHEN v.enabled THEN floor(v.threshold_value)::bigint END AS bound
                FROM llm_usage u
                LEFT JOIN LATERAL (
                    SELECT enabled, threshold_value FROM harness_rule_versions
                    WHERE rule_id = %s AND updated_at <= u.created_at
                    ORDER BY version DESC LIMIT 1
                ) v ON u.input_tokens IS NULL OR u.output_tokens IS NULL
                WHERE u.user_id = %s AND u.created_at >= %s AND u.created_at < %s
            ) rows
            """,
            (RuleId.LIM_TOKEN_01.value, user_id, start, end),
        ).fetchone()
    limit = None if config is None else int(config["per_learner_daily_token_limit"])
    unknown = int(usage["unknown"])
    if usage["unbounded"]:
        return DailyUsage(None, limit, unknown_calls=unknown)
    estimated = int(usage["estimated"])
    return DailyUsage(int(usage["known"]) + estimated, limit, estimated_tokens=estimated, unknown_calls=unknown)


# ---------- 이벤트 ----------


def save_event(db: Connection, event: HarnessEvent, *, turn_id: str | None = None) -> bool:
    """차단 이벤트를 저장한다. 새로 저장하면 True, 같은 내용이 이미 있으면 False.

    event_id는 이벤트를 만들 때 한 번 정한 값(evt-…)이라 다른 요청끼리 합쳐지지 않는다.
    같은 event_id에 내용이 다른 행이 있으면 EventConflictError. exam_session_id는 컬럼이 없어 저장하지 않는다.
    turn_id는 튜터 기능에서만 쓸 수 있다(DB 제약과 같다).
    """
    if not isinstance(event, HarnessEvent):
        raise TypeError("event must be HarnessEvent")
    if not isinstance(event.event_id, str) or not event.event_id.startswith("evt-") or len(event.event_id) <= 4:
        raise ValueError("event_id must look like evt-…")
    _require_aware("created_at", event.created_at)
    if turn_id is not None:
        _require_text("turn_id", turn_id)
        if event.feature != "tutor":
            raise ValueError("turn_id is allowed only for tutor events")
    values = {
        "event_id": event.event_id, "feature": event.feature, "user_id": event.user_id,
        "thread_id": event.thread_id, "turn_id": turn_id, "rule_id": event.rule_id,
        "rule_version": event.rule_version, "outcome": event.outcome, "reason": event.reason,
        "created_at": event.created_at, "request_id": event.request_id, "trace_id": event.trace_id,
    }
    columns = ", ".join(_EVENT_COLUMNS)
    placeholders = ", ".join(f"%({c})s" for c in _EVENT_COLUMNS)
    with db.cursor(row_factory=dict_row) as cur:
        inserted = cur.execute(
            f"INSERT INTO harness_events ({columns}) VALUES ({placeholders}) ON CONFLICT (event_id) DO NOTHING RETURNING event_id",
            values,
        ).fetchone()
        if inserted is not None:
            return True
        existing = cur.execute(f"SELECT {columns} FROM harness_events WHERE event_id = %s", (event.event_id,)).fetchone()
    if existing != values:
        raise EventConflictError("event_id is already used by a different event")
    return False
