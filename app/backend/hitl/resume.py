from secrets import token_hex

from psycopg.types.json import Jsonb

from app.backend.auth.accounts import AuthDatabase


class ResumeDataError(ValueError):
    pass


def resume_appeal(db: AuthDatabase, job: dict) -> None:
    payload = job["payload"]
    action = payload.get("action") if isinstance(payload, dict) else None
    if action not in ("correct", "maintain"):
        raise ResumeDataError("invalid_decision_action")

    appeal = db.execute(
        """
        SELECT p.status, p.decided_at, p.decided_by, p.decision_score, p.decision_reason,
            a.attempt_id, a.status AS attempt_status, a.total_score, a.final_score, a.max_score,
            decider.name AS decider_name
        FROM appeals p
        JOIN quiz_attempts a ON a.attempt_id = p.attempt_id
        JOIN questions q ON q.question_id = a.question_id
        LEFT JOIN users decider ON decider.user_id = p.decided_by
        WHERE p.appeal_id = %s AND p.thread_id = %s AND q.question_type = 'essay'
        FOR NO KEY UPDATE OF p, a
        """,
        (job["subject_id"], job["thread_id"]),
    ).fetchone()
    if appeal is None:
        raise ResumeDataError("appeal_missing_or_mismatched")

    score = appeal["decision_score"]
    if (
        appeal["decided_at"] is None
        or appeal["decided_by"] is None
        or appeal["decider_name"] is None
        or not appeal["decision_reason"]
        or score is None
        or not 0 <= score <= appeal["max_score"]
    ):
        raise ResumeDataError("invalid_recorded_decision")

    resolved = "corrected" if action == "correct" else "maintained"
    if appeal["status"] == resolved and appeal["attempt_status"] == resolved and appeal["final_score"] == score:
        return
    if appeal["status"] != "pending_instructor" or appeal["attempt_status"] != "appealed":
        raise ResumeDataError("appeal_or_attempt_not_pending")

    if action == "correct":
        db.execute(
            "UPDATE quiz_attempts SET final_score = %s, status = 'corrected' WHERE attempt_id = %s",
            (score, appeal["attempt_id"]),
        )
        record_audit(
            db, job, appeal, "grade.correct_score", "quiz_attempt",
            appeal["attempt_id"], appeal["attempt_status"], resolved,
        )
    else:
        if score != appeal["total_score"] or score != appeal["final_score"]:
            raise ResumeDataError("maintain_score_mismatch")
        db.execute("UPDATE quiz_attempts SET status = 'maintained' WHERE attempt_id = %s", (appeal["attempt_id"],))

    db.execute("UPDATE appeals SET status = %s WHERE appeal_id = %s", (resolved, job["subject_id"]))
    record_audit(db, job, appeal, f"hitl.appeal.{action}", "appeal", job["subject_id"], appeal["status"], resolved)


def record_audit(
    db: AuthDatabase, job: dict, appeal: dict, action: str, target_type: str, target_id: str,
    before_status: str, after_status: str,
) -> None:
    db.execute(
        """
        INSERT INTO audit_logs (
            audit_id, actor_user_id, actor_name, actor_role, action, target_type, target_id,
            before_data, after_data, request_id, approval_id, approval_type, thread_id, resume, created_at
        )
        VALUES (
            %s, %s, %s, 'instructor', %s, %s, %s,
            jsonb_build_object('score', %s::numeric, 'status', %s::text),
            jsonb_build_object('score', %s::numeric, 'status', %s::text, 'reason', %s::text),
            %s, %s, 'appeal', %s, %s, clock_timestamp()
        )
        """,
        (
            f"aud-{token_hex(16)}", appeal["decided_by"], appeal["decider_name"], action, target_type, target_id,
            appeal["final_score"], before_status, appeal["decision_score"], after_status, appeal["decision_reason"],
            job["request_id"], job["subject_id"], job["thread_id"], Jsonb({
                "action": job["payload"]["action"], "thread_id": job["thread_id"], "subjectId": job["subject_id"],
            }),
        ),
    )
