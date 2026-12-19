from decimal import Decimal

from app.backend.assessment.schemas import (
    QuizAttempt,
    QuizResult,
    QuizSessionSummary,
    SubmittedUnitQuizSession,
    UnitQuizSession,
)
from app.backend.auth.accounts import AuthDatabase

QUESTION_COLUMNS = """
    q.question_id, q.question_type AS "questionType", q.prompt, q.difficulty,
    q.max_score AS question_max_score, q.source_refs AS "sourceRefs", q.choices, q.rubric,
    CASE WHEN s.submitted_at IS NOT NULL THEN q.correct_choice END AS "correctChoice",
    CASE WHEN s.submitted_at IS NOT NULL THEN q.explanation END AS explanation
"""

ATTEMPT_COLUMNS = """
    a.attempt_id, a.answer, a.chosen_choice AS "chosenChoice", a.graded_items AS "gradedItems",
    a.total_score AS "totalScore", a.max_score AS "maxScore", a.final_score AS "finalScore",
    a.status, a.submitted_at AS answer_submitted_at, p.appeal_id AS "appealId"
"""


def question_data(row: dict) -> dict:
    return {
        "id": row["question_id"],
        "unitId": row["unitId"],
        "unitTitle": row["unitTitle"],
        "questionType": row["questionType"],
        "prompt": row["prompt"],
        "difficulty": row["difficulty"],
        "maxScore": row["question_max_score"],
        "sourceRefs": row["sourceRefs"],
        "choices": row["choices"],
        "rubric": row["rubric"],
        "correctChoice": row["correctChoice"],
        "explanation": row["explanation"],
    }


def build_attempt(row: dict, question: dict, user_id: str, session_id: str) -> QuizAttempt:
    return QuizAttempt.model_validate({
        "id": row["attempt_id"],
        "sessionId": session_id,
        "userId": user_id,
        "question": question,
        "answer": row["answer"],
        "chosenChoice": row["chosenChoice"],
        "gradedItems": row["gradedItems"],
        "totalScore": row["totalScore"],
        "maxScore": row["maxScore"],
        "finalScore": row["finalScore"],
        "status": row["status"],
        "appealId": row["appealId"],
        "submittedAt": row["answer_submitted_at"],
    })


def list_attempts(db: AuthDatabase, user_id: str) -> list[QuizAttempt]:
    rows = db.execute(
        f"""
        SELECT a.session_id, s.unit_id AS "unitId", u.title AS "unitTitle",
            {QUESTION_COLUMNS}, {ATTEMPT_COLUMNS}
        FROM quiz_attempts a
        JOIN unit_quiz_sessions s ON s.session_id = a.session_id AND s.user_id = a.user_id
        JOIN units u ON u.unit_id = s.unit_id
        JOIN questions q ON q.question_id = a.question_id
        LEFT JOIN appeals p ON p.attempt_id = a.attempt_id
        WHERE a.user_id = %s AND s.submitted_at IS NOT NULL
        ORDER BY a.submitted_at DESC, a.attempt_id DESC
        """,
        (user_id,),
    ).fetchall()
    return [build_attempt(row, question_data(row), user_id, row["session_id"]) for row in rows]


def list_session_summaries(db: AuthDatabase, user_id: str) -> list[QuizSessionSummary]:
    rows = db.execute(
        """
        SELECT s.session_id AS id, s.unit_id AS "unitId", u.title AS "unitTitle", s.round_no AS "roundNo",
            s.started_at AS "startedAt", s.submitted_at AS "submittedAt", count(i.question_id) AS "itemCount",
            CASE WHEN s.submitted_at IS NOT NULL THEN
                coalesce(sum(a.final_score / a.max_score) / nullif(count(i.question_id), 0), 0)
            END AS accuracy
        FROM unit_quiz_sessions s
        JOIN units u USING (unit_id)
        LEFT JOIN unit_quiz_session_items i USING (session_id)
        LEFT JOIN quiz_attempts a
            ON a.session_id = s.session_id AND a.question_id = i.question_id AND a.user_id = s.user_id
        WHERE s.user_id = %s
        GROUP BY s.session_id, u.title
        ORDER BY s.started_at DESC, s.session_id DESC
        """,
        (user_id,),
    ).fetchall()
    return [QuizSessionSummary.model_validate(row) for row in rows]


def read_session(db: AuthDatabase, user_id: str, session_id: str) -> UnitQuizSession | SubmittedUnitQuizSession | None:
    rows = db.execute(
        f"""
        SELECT s.session_id AS id, s.unit_id AS "unitId", u.course_id AS "courseId", u.title AS "unitTitle",
            s.round_no AS "roundNo", s.started_at AS "startedAt", s.submitted_at AS "submittedAt",
            i.position, {QUESTION_COLUMNS}, {ATTEMPT_COLUMNS}
        FROM unit_quiz_sessions s
        JOIN units u USING (unit_id)
        LEFT JOIN unit_quiz_session_items i USING (session_id)
        LEFT JOIN questions q ON q.question_id = i.question_id
        LEFT JOIN quiz_attempts a
            ON s.submitted_at IS NOT NULL AND a.session_id = s.session_id
                AND a.question_id = i.question_id AND a.user_id = s.user_id
        LEFT JOIN appeals p ON p.attempt_id = a.attempt_id
        WHERE s.session_id = %s AND s.user_id = %s
        ORDER BY i.position
        """,
        (session_id, user_id),
    ).fetchall()
    if not rows:
        return None

    session = rows[0]
    items = []
    attempts = []
    question_rows = [row for row in rows if row["position"] is not None]
    for row in question_rows:
        question = question_data(row)
        items.append({"position": row["position"], "question": question})
        if row["attempt_id"] is not None:
            attempts.append(build_attempt(row, question, user_id, session_id))

    if session["submittedAt"] is None:
        return UnitQuizSession.model_validate({**session, "items": items})
    return SubmittedUnitQuizSession.model_validate({
        **session,
        "items": items,
        "attempts": attempts,
        "result": summarize_result(question_rows),
    })


def summarize_result(rows: list[dict]) -> QuizResult:
    mcq_rows = [row for row in rows if row["questionType"] == "mcq"]
    essay_rows = [row for row in rows if row["questionType"] == "essay"]
    answered = [row for row in rows if row["attempt_id"] is not None]
    score_ratios = sum((row["finalScore"] / row["maxScore"] for row in answered), Decimal(0))
    return QuizResult(
        mcq={
            "total": len(mcq_rows),
            "correct": sum(row["finalScore"] == row["maxScore"] for row in mcq_rows if row["attempt_id"] is not None),
        },
        essay={
            "total": len(essay_rows),
            "score": sum(row["finalScore"] for row in essay_rows if row["attempt_id"] is not None),
            "maxScore": sum(row["question_max_score"] for row in essay_rows),
        },
        answered=len(answered),
        accuracy=score_ratios / len(rows) if rows else 0,
    )
