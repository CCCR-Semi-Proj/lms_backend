from app.backend.admin.schemas import HarnessRule, HarnessRuleVersion
from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError

VERSION_FIELDS = """
    v.version, v.stage, v.name, v.description, v.enabled,
    CASE WHEN v.threshold_value IS NOT NULL THEN
        jsonb_build_object('label', coalesce(v.threshold_label, '기준값'), 'value', v.threshold_value)
    END AS threshold,
    v.updated_at AS "updatedAt", coalesce(actor.name, 'system') AS "updatedBy"
"""


def read_harness_rules(db: AuthDatabase) -> list[HarnessRule]:
    rows = db.execute(
        f"""
        WITH latest_versions AS (
            SELECT DISTINCT ON (rule_id) rule_id, version, stage, name, description, enabled,
                threshold_value, threshold_label, updated_at, updated_by
            FROM harness_rule_versions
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
        """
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
