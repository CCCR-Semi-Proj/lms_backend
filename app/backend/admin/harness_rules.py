from app.backend.admin.schemas import HarnessRule, HarnessRuleVersion, UpdateHarnessRule
from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError
from app.safety.harness.rules import MANDATORY_RULES, RuleId, RuleVersion, next_version

VERSION_FIELDS = """
    v.version, v.stage, v.name, v.description, v.enabled,
    CASE WHEN v.threshold_value IS NOT NULL THEN
        jsonb_build_object('label', coalesce(v.threshold_label, '기준값'), 'value', v.threshold_value)
    END AS threshold,
    v.updated_at AS "updatedAt", coalesce(actor.name, 'system') AS "updatedBy"
"""


def read_harness_rules(db: AuthDatabase, rule_id: str | None = None) -> list[HarnessRule]:
    rows = db.execute(
        f"""
        WITH latest_versions AS (
            SELECT DISTINCT ON (rule_id) rule_id, version, stage, name, description, enabled,
                threshold_value, threshold_label, updated_at, updated_by
            FROM harness_rule_versions
            WHERE (%s::text IS NULL OR rule_id = %s)
            ORDER BY rule_id, version DESC
        ),
        counts AS (
            SELECT e.rule_id,
                count(*) FILTER (WHERE e.outcome = 'blocked') AS blocks,
                count(*) FILTER (WHERE r.ai_classification->>'label' = 'false_positive') AS predicted_false_positives,
                count(*) FILTER (WHERE r.status = 'false_positive') AS confirmed_false_positives
            FROM harness_events e
            LEFT JOIN block_reports r ON r.event_id = e.event_id
            GROUP BY e.rule_id
        )
        SELECT v.rule_id AS id, {VERSION_FIELDS},
            coalesce(c.blocks, 0) AS "blockCount",
            coalesce(c.predicted_false_positives, 0) AS "falsePositiveCount",
            coalesce(c.confirmed_false_positives, 0) AS "confirmedFalsePositives"
        FROM latest_versions v
        LEFT JOIN users actor ON actor.user_id = v.updated_by
        LEFT JOIN counts c ON c.rule_id = v.rule_id
        ORDER BY v.rule_id
        """,
        (rule_id, rule_id),
    ).fetchall()
    return [HarnessRule.model_validate(row) for row in rows]


def read_harness_rule_versions(db: AuthDatabase, rule_id: str) -> list[HarnessRuleVersion]:
    rows = db.execute(
        f"""
        SELECT r.rule_id AS "ruleId", {VERSION_FIELDS}
        FROM harness_rules r
        LEFT JOIN harness_rule_versions v ON v.rule_id = r.rule_id
        LEFT JOIN users actor ON actor.user_id = v.updated_by
        WHERE r.rule_id = %s
        ORDER BY v.version DESC
        """,
        (rule_id,),
    ).fetchall()
    if not rows:
        raise ApiError(404, "NOT_FOUND", "하네스 규칙을 찾을 수 없습니다.")
    return [HarnessRuleVersion.model_validate(row) for row in rows if row["version"] is not None]


PROTECTED_RULES = MANDATORY_RULES | {RuleId.PRE_INJ_01, RuleId.POST_SEC_02, RuleId.POST_SAFE_01}


def update_harness_rule(
    db: AuthDatabase, rule_id: str, actor_id: str, body: UpdateHarnessRule,
) -> tuple[HarnessRule, HarnessRule]:
    if rule_id not in {rule.value for rule in RuleId}:
        raise ApiError(404, "NOT_FOUND", "하네스 규칙을 찾을 수 없습니다.")
    # Lock the stable parent row so concurrent edits always append consecutive versions.
    rule = db.execute("SELECT 1 FROM harness_rules WHERE rule_id = %s FOR NO KEY UPDATE", (rule_id,)).fetchone()
    if rule is None:
        raise ApiError(404, "NOT_FOUND", "하네스 규칙을 찾을 수 없습니다.")
    row = db.execute(
        """
        SELECT rule_id, version, stage, name, description, enabled, threshold_value, threshold_label, updated_at, updated_by
        FROM harness_rule_versions WHERE rule_id = %s ORDER BY version DESC LIMIT 1
        """,
        (rule_id,),
    ).fetchone()
    if row is None:
        raise ApiError(409, "RULE_NOT_INITIALIZED", "초기 하네스 규칙을 등록한 뒤 변경하세요.")
    if not body:
        raise ApiError(400, "INVALID_HARNESS_RULE", "변경할 하네스 설정을 입력하세요.")
    if rule_id in PROTECTED_RULES and body.get("enabled") is False:
        raise ApiError(400, "PROTECTED_HARNESS_RULE", "필수 안전 검사는 현재 보호 수준을 유지해야 합니다.")
    (before,) = read_harness_rules(db, rule_id)
    try:
        current = RuleVersion(**row)
        version = next_version(
            current, updated_by=actor_id, updated_at=db.execute("SELECT clock_timestamp() AS now").fetchone()["now"],
            enabled=body.get("enabled"), threshold_value=body.get("thresholdValue"),
        )
    except ValueError:
        raise ApiError(400, "INVALID_HARNESS_RULE", "규칙에서 허용하는 설정과 기준값을 확인하세요.") from None
    if version.rule_id is RuleId.PRE_INJ_01 and version.threshold_value > current.threshold_value:
        raise ApiError(400, "PROTECTED_HARNESS_RULE", "필수 안전 검사는 현재 보호 수준을 유지해야 합니다.")

    db.execute(
        """
        INSERT INTO harness_rule_versions (
            rule_id, version, stage, name, description, enabled, threshold_value, threshold_label, updated_at, updated_by
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            rule_id, version.version, version.stage.value, version.name, version.description, version.enabled,
            version.threshold_value, version.threshold_label, version.updated_at, version.updated_by,
        ),
    )
    (after,) = read_harness_rules(db, rule_id)
    return before, after
