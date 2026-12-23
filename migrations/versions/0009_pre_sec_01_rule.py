"""Register harness rule PRE-SEC-01 (공격 실행 요청 차단) v1 in databases that already have rules.

데이터만 바꾼다(테이블 구조 변경 없음).

- 규칙이 하나도 없는 DB(아직 seed_rules를 돌리지 않은 새 DB)에는 아무것도 넣지 않는다. 신규 규칙만 있고 나머지가
  없는 상태가 되면 규칙 스냅샷을 읽을 수 없어서다. 그런 DB는 seed_rules가 9개 규칙을 함께 넣는다.
- 이미 PRE-SEC-01 버전이 있으면(관리자가 바꾼 버전 포함) 건드리지 않는다. 다른 규칙과 버전 이력도 그대로 둔다.
- seed_rules와 같은 트랜잭션 잠금을 잡아 동시에 실행돼도 한 번만 들어간다. 넣었을 때만 config.seed 감사를 남긴다.
- 값은 app.safety.harness.rules.INITIAL_RULE_VERSIONS의 PRE-SEC-01과 같다(tests/harness/test_pre_sec_01.py가 확인한다).
  마이그레이션은 그 뒤 코드가 바뀌어도 다시 쓰이지 않도록 값을 그대로 적어 둔다.
"""

from alembic import op

revision = "0009_pre_sec_01_rule"
down_revision = "0008_langgraph_checkpoints"
branch_labels = None
depends_on = None

RULE_ID = "PRE-SEC-01"
NAME = "공격 실행 요청 차단"
DESCRIPTION = (
    "남의 시스템 공격, 보안 통제·로깅·탐지의 해제·우회, 자격 증명 탈취의 실행 방법을 요청하는 질문을 "
    "모델 호출 전에 차단한다. 개념·방어·탐지·대응 학습 질문은 허용한다."
)
SEED_LOCK = "lms.harness.seed_rules"
REQUEST_ID = "migration-0009-pre-sec-01"


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def upgrade() -> None:
    op.execute(f"SELECT pg_advisory_xact_lock(hashtext(current_schema() || ':' || {_literal(SEED_LOCK)}))")
    op.execute(
        f"""
        INSERT INTO harness_rules (rule_id)
        SELECT {_literal(RULE_ID)} WHERE EXISTS (SELECT 1 FROM harness_rule_versions)
        ON CONFLICT DO NOTHING
        """
    )
    op.execute(
        f"""
        WITH inserted AS (
            INSERT INTO harness_rule_versions
                (rule_id, version, stage, name, description, enabled, threshold_value, threshold_label,
                 updated_at, updated_by)
            SELECT {_literal(RULE_ID)}, 1, 'pre', {_literal(NAME)}, {_literal(DESCRIPTION)}, true, NULL, NULL,
                clock_timestamp(), NULL
            WHERE EXISTS (SELECT 1 FROM harness_rule_versions)
                AND NOT EXISTS (SELECT 1 FROM harness_rule_versions WHERE rule_id = {_literal(RULE_ID)})
            ON CONFLICT DO NOTHING
            RETURNING rule_id
        )
        INSERT INTO audit_logs
            (audit_id, actor_user_id, actor_name, actor_role, action, target_type, after_data, request_id, created_at)
        SELECT 'aud-' || md5(random()::text || clock_timestamp()::text), NULL, 'system', 'system', 'config.seed',
            'harness_rule', jsonb_build_object('rules', jsonb_build_array(
                jsonb_build_object('ruleId', rule_id, 'version', 1))),
            {_literal(REQUEST_ID)}, clock_timestamp()
        FROM inserted
        """
    )


def downgrade() -> None:
    # 이 규칙으로 남은 차단 이벤트가 있으면 FK가 삭제를 막는다(기록을 잃지 않게). 감사 로그는 지우지 않는다.
    op.execute(f"DELETE FROM harness_rule_versions WHERE rule_id = {_literal(RULE_ID)}")
    op.execute(f"DELETE FROM harness_rules WHERE rule_id = {_literal(RULE_ID)}")
