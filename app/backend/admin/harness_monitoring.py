from app.backend.admin.schemas import RuleReviewItem, SecurityIncident
from app.backend.auth.accounts import AuthDatabase


def read_review_queue(db: AuthDatabase) -> list[RuleReviewItem]:
    rows = db.execute(
        """
        WITH confirmed AS (
            SELECT e.rule_id, e.turn_id, r.report_id, r.decided_at,
                count(*) OVER (PARTITION BY e.rule_id) AS confirmed_count,
                row_number() OVER (
                    PARTITION BY e.rule_id ORDER BY r.decided_at DESC NULLS LAST, r.report_id DESC
                ) AS position
            FROM block_reports r
            JOIN harness_events e ON e.event_id = r.event_id
            WHERE r.status = 'false_positive'
        ),
        latest_names AS (
            SELECT DISTINCT ON (rule_id) rule_id, name
            FROM harness_rule_versions
            ORDER BY rule_id, version DESC
        )
        SELECT c.rule_id AS "ruleId", v.name AS "ruleName", c.confirmed_count AS "confirmedFalsePositives",
            coalesce(
                jsonb_agg(
                    jsonb_build_object(
                        'reportId', c.report_id, 'question', coalesce(t.safe_message, ''), 'decidedAt', c.decided_at
                    )
                    ORDER BY c.position
                ) FILTER (WHERE c.position <= 5 AND c.decided_at IS NOT NULL),
                '[]'::jsonb
            ) AS "recentReports"
        FROM confirmed c
        JOIN latest_names v ON v.rule_id = c.rule_id
        LEFT JOIN tutor_turns t ON t.turn_id = c.turn_id AND c.position <= 5
        WHERE c.confirmed_count >= 2
        GROUP BY c.rule_id, v.name, c.confirmed_count
        ORDER BY c.confirmed_count DESC, c.rule_id
        """
    ).fetchall()
    return [RuleReviewItem.model_validate(row) for row in rows]


def read_security_incidents(db: AuthDatabase) -> list[SecurityIncident]:
    rows = db.execute(
        """
        SELECT incident_id AS id, event_id AS "eventId", user_id AS "userId", request_id,
            type, severity, status, summary, created_at AS "createdAt"
        FROM security_incidents
        ORDER BY created_at DESC, incident_id DESC
        """
    ).fetchall()
    return [SecurityIncident.model_validate(row) for row in rows]
