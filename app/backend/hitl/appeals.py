from secrets import token_hex

from psycopg.types.json import Jsonb

from app.backend.assessment.history import QUESTION_COLUMNS, question_data
from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError
from app.backend.hitl.schemas import Appeal, AppealDecisionAccepted, CreateAppeal, DecideAppeal


def read_appeals(
    db: AuthDatabase, user_id: str, appeal_id: str | None = None,
    *, instructor: bool = False, decided: bool | None = None,
) -> list[Appeal]:
    rows = db.execute(
        f"""
        SELECT p.appeal_id AS id, p.attempt_id AS "attemptId", p.thread_id AS "threadId",
            a.user_id AS "userId", learner.name AS "userName", u.course_id AS "courseId",
            u.unit_id AS "unitId", u.title AS "unitTitle", {QUESTION_COLUMNS},
            a.answer, a.graded_items AS "gradedItems", a.total_score AS "originalScore",
            a.final_score AS "finalScore", p.reason, p.status, p.created_at AS "createdAt",
            p.ai_review_items, p.ai_suggested_score,
            p.decided_by, p.decision_reason, p.decided_at, p.decision_score, decider.name AS decided_by_name,
            CASE
                WHEN resume.payload->>'action' IN ('correct', 'maintain') THEN resume.payload->>'action'
                WHEN p.status = 'corrected' THEN 'correct'
                WHEN p.status = 'maintained' THEN 'maintain'
            END AS decision_action,
            CASE WHEN resume.job_type IS NOT NULL THEN jsonb_build_object(
                'jobType', resume.job_type, 'subjectId', resume.subject_id, 'thread_id', resume.thread_id,
                'status', resume.status, 'attempts', resume.attempts, 'lastError', resume.last_error,
                'createdAt', resume.created_at, 'updatedAt', resume.updated_at
            ) END AS job
        FROM appeals p
        JOIN quiz_attempts a ON a.attempt_id = p.attempt_id
        JOIN unit_quiz_sessions s ON s.session_id = a.session_id
        JOIN users learner ON learner.user_id = a.user_id
        JOIN questions q ON q.question_id = a.question_id
        JOIN units u ON u.unit_id = q.unit_id
        LEFT JOIN users decider ON decider.user_id = p.decided_by
        LEFT JOIN workflow_jobs resume ON resume.job_type = 'resume_appeal' AND resume.subject_id = p.appeal_id
        WHERE CASE WHEN %s THEN EXISTS (
            SELECT 1 FROM course_memberships m WHERE m.user_id = %s AND m.course_id = u.course_id
        ) ELSE a.user_id = %s END
            AND (%s::text IS NULL OR p.appeal_id = %s)
            AND (%s::boolean IS NULL OR (p.decided_at IS NOT NULL) = %s)
        ORDER BY p.created_at DESC, p.appeal_id DESC
        """,
        (instructor, user_id, user_id, appeal_id, appeal_id, decided, decided),
    ).fetchall()

    appeals = []
    for row in rows:
        data = {**row, "question": question_data(row)}
        if row["ai_review_items"] is not None and row["ai_suggested_score"] is not None:
            data["aiReview"] = {"items": row["ai_review_items"], "suggestedScore": row["ai_suggested_score"]}
        if row["decided_at"] is not None and row["decision_action"] is not None:
            data["decision"] = {
                "action": row["decision_action"], "decisionScore": row["decision_score"],
                "reason": row["decision_reason"], "decidedBy": row["decided_by"],
                "decidedByName": row["decided_by_name"], "decidedAt": row["decided_at"],
            }
        appeals.append(Appeal.model_validate(data))
    return appeals


def create_appeal(db: AuthDatabase, user_id: str, body: CreateAppeal, request_id: str) -> Appeal:
    attempt = db.execute(
        """
        SELECT q.question_type FROM quiz_attempts a
        JOIN questions q ON q.question_id = a.question_id
        JOIN unit_quiz_sessions s ON s.session_id = a.session_id
        WHERE a.attempt_id = %s AND a.user_id = %s AND s.submitted_at IS NOT NULL
        FOR NO KEY UPDATE OF a
        """,
        (body.attemptId, user_id),
    ).fetchone()
    if attempt is None:
        raise ApiError(404, "NOT_FOUND", "답안 기록을 찾을 수 없습니다.")
    if attempt["question_type"] != "essay":
        raise ApiError(400, "NOT_APPEALABLE", "서술형 답안만 이의신청할 수 있습니다.")
    reason = body.reason.strip()
    if not reason:
        raise ApiError(400, "EMPTY_REASON", "이의신청 사유를 입력하세요.")

    identifier = token_hex(16)
    appeal_id = f"apl-{identifier}"
    thread_id = f"thr_appeal_{identifier}"
    saved = db.execute(
        """
        INSERT INTO appeals (appeal_id, attempt_id, thread_id, reason, status, created_at)
        VALUES (%s, %s, %s, %s, 'ai_reviewing', clock_timestamp())
        ON CONFLICT (attempt_id) DO NOTHING
        RETURNING created_at
        """,
        (appeal_id, body.attemptId, thread_id, reason),
    ).fetchone()
    if saved is None:
        raise ApiError(409, "ALREADY_APPEALED", "이미 이의신청한 답안입니다.")

    db.execute("UPDATE quiz_attempts SET status = 'appealed' WHERE attempt_id = %s", (body.attemptId,))
    db.execute(
        """
        INSERT INTO workflow_jobs (
            job_type, subject_id, thread_id, status, payload, request_id, created_at, updated_at
        )
        VALUES ('review_appeal', %s, %s, 'queued', %s, %s, %s, %s)
        """,
        (appeal_id, thread_id, Jsonb({"attemptId": body.attemptId}), request_id, saved["created_at"], saved["created_at"]),
    )
    (appeal,) = read_appeals(db, user_id, appeal_id)
    return appeal


def appeal_course(db: AuthDatabase, appeal_id: str) -> str:
    result = db.execute(
        """
        SELECT u.course_id FROM appeals p
        JOIN quiz_attempts a ON a.attempt_id = p.attempt_id
        JOIN questions q ON q.question_id = a.question_id
        JOIN units u ON u.unit_id = q.unit_id
        WHERE p.appeal_id = %s
        """,
        (appeal_id,),
    ).fetchone()
    if result is None:
        raise ApiError(404, "NOT_FOUND", "이의신청을 찾을 수 없습니다.")
    return result["course_id"]


def decide_appeal(
    db: AuthDatabase, instructor_id: str, appeal_id: str, body: DecideAppeal, request_id: str,
) -> AppealDecisionAccepted:
    appeal = db.execute(
        """
        SELECT p.decided_at, p.status, p.thread_id, a.total_score, a.max_score
        FROM appeals p JOIN quiz_attempts a ON a.attempt_id = p.attempt_id
        WHERE p.appeal_id = %s
        FOR NO KEY UPDATE OF p
        """,
        (appeal_id,),
    ).fetchone()
    if appeal is None:
        raise ApiError(404, "NOT_FOUND", "이의신청을 찾을 수 없습니다.")
    if appeal["decided_at"] is not None or appeal["status"] in ("corrected", "maintained"):
        raise ApiError(409, "ALREADY_DECIDED", "이미 결정한 이의신청입니다.")
    if appeal["status"] != "pending_instructor":
        raise ApiError(409, "APPEAL_NOT_READY", "재평가가 끝나면 이의신청을 결정할 수 있습니다.")

    reason = body.reason.strip()
    if not reason:
        raise ApiError(400, "EMPTY_REASON", "결정 사유를 입력하세요.")
    score = appeal["total_score"]
    if body.action == "correct":
        score = body.finalScore
        if score is None or not 0 <= score <= appeal["max_score"]:
            raise ApiError(400, "INVALID_SCORE", "정정 점수는 0점 이상 문항 배점 이하여야 합니다.")

    decision = db.execute(
        """
        UPDATE appeals
        SET decided_by = %s, decision_reason = %s, decision_score = %s, decided_at = clock_timestamp()
        WHERE appeal_id = %s
        RETURNING decided_at
        """,
        (instructor_id, reason, score, appeal_id),
    ).fetchone()
    db.execute(
        """
        INSERT INTO workflow_jobs (
            job_type, subject_id, thread_id, status, payload, request_id, created_at, updated_at
        )
        VALUES ('resume_appeal', %s, %s, 'queued', %s, %s, %s, %s)
        """,
        (appeal_id, appeal["thread_id"], Jsonb({"action": body.action}), request_id,
         decision["decided_at"], decision["decided_at"]),
    )
    (item,) = read_appeals(db, instructor_id, appeal_id, instructor=True)
    return AppealDecisionAccepted(job=item.job, item=item)
