from pydantic import JsonValue

from app.backend.admin.schemas import AuditLog
from app.backend.auth.accounts import AuthDatabase

PRIVATE_FIELDS = frozenset({
    "acceptedanswer", "accesskeyid", "accesstoken", "apikey", "authorization", "awsaccesskeyid",
    "awssecretaccesskey", "awssessiontoken", "clientsecret", "cookie", "credential", "credentials",
    "idtoken", "jwtsecretkey", "password", "passwordhash", "pgpassword", "privategradingmaterial",
    "privatekey", "refreshtoken", "secretaccesskey", "secretkey", "sessiontoken", "token",
})


def public_audit_data(value: JsonValue) -> JsonValue:
    if isinstance(value, list):
        return [public_audit_data(item) for item in value]
    if isinstance(value, dict):
        return {
            key: public_audit_data(item)
            for key, item in value.items()
            if "".join(character for character in key.casefold() if character.isalnum()) not in PRIVATE_FIELDS
        }
    return value


def read_audit_logs(db: AuthDatabase) -> list[AuditLog]:
    rows = db.execute(
        """
        SELECT audit_id AS id, actor_user_id AS "actorUserId", actor_name AS "actorName", actor_role AS "actorRole",
            action, target_type AS "targetType", target_id AS "targetId",
            before_data AS before, after_data AS after, request_id, trace_id, thread_id, exam_session_id,
            approval_id, approval_type AS "approvalType", created_at AS "createdAt",
            CASE WHEN jsonb_typeof(resume->'action') = 'string'
                AND jsonb_typeof(resume->'thread_id') = 'string'
                AND jsonb_typeof(resume->'subjectId') = 'string'
                THEN resume
            END AS resume
        FROM audit_logs
        ORDER BY created_at DESC, audit_id DESC
        LIMIT 200
        """
    ).fetchall()
    return [
        AuditLog.model_validate({
            **row, "before": public_audit_data(row["before"]), "after": public_audit_data(row["after"]),
        })
        for row in rows
    ]
