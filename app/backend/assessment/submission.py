from decimal import Decimal
from secrets import token_hex
from typing import Annotated
from unicodedata import normalize

from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field, StringConstraints, TypeAdapter, ValidationError

from app.backend.assessment.history import read_session
from app.backend.assessment.schemas import GradedItem, QuizAnswer, SubmittedUnitQuizSession
from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError


class KeywordRubricItem(BaseModel):
    rubricId: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    criterion: str
    points: Annotated[Decimal, Field(gt=0)]
    strict: Annotated[
        list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]],
        Field(min_length=1),
    ]


KEYWORD_RUBRIC = TypeAdapter(list[KeywordRubricItem])


def validate_answers(answers: list[QuizAnswer], questions: dict[str, dict]) -> None:
    seen: set[str] = set()
    for answer in answers:
        question = questions.get(answer.questionId)
        if question is None:
            raise ApiError(400, "QUESTION_NOT_IN_SESSION", "이 회차에 출제된 문항이 아닙니다.")
        if answer.questionId in seen:
            raise ApiError(400, "DUPLICATE_ANSWER", "같은 문항의 답안이 두 번 들어 있습니다.")
        seen.add(answer.questionId)

        choice = answer.chosenChoice
        text = answer.answer
        if (choice is None) == (text is None):
            raise ApiError(400, "INVALID_ANSWER", "보기 번호와 서술형 답안 중 하나만 보내세요.")
        if question["question_type"] == "mcq":
            if choice is None or not 0 <= choice < len(question["choices"]):
                raise ApiError(400, "INVALID_CHOICE", "유효한 보기 번호를 선택하세요.")
        elif text is None or not text.strip():
            raise ApiError(400, "EMPTY_ANSWER", "서술형 답안을 입력하세요.")


def normalize_for_grading(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def grade_essay(answer: str, question: dict) -> tuple[Decimal, list[dict]]:
    unavailable = ApiError(503, "GRADER_UNAVAILABLE", "서술형 채점 규칙을 사용할 수 없습니다. 나중에 다시 제출해 주세요.")
    try:
        rubric = KEYWORD_RUBRIC.validate_python(question["rubric"])
    except ValidationError:
        raise unavailable from None
    if (
        len({item.rubricId for item in rubric}) != len(rubric)
        or sum(item.points for item in rubric) != question["max_score"]
    ):
        raise unavailable

    normalized_answer = normalize_for_grading(answer)
    total = Decimal(0)
    graded = []
    for item in rubric:
        keywords = [normalize_for_grading(term) for term in item.strict]
        if not all(keywords):
            raise unavailable
        matched = any(keyword in normalized_answer for keyword in keywords)
        earned = item.points if matched else Decimal(0)
        total += earned
        graded.append(GradedItem(
            rubricId=item.rubricId, criterion=item.criterion, points=item.points, earned=earned,
            rationale=(
                "답안에서 채점 기준에 해당하는 표현을 확인했습니다." if matched
                else "답안에서 이 채점 기준에 해당하는 표현을 확인하지 못했습니다."
            ),
        ).model_dump(exclude_none=True))
    return total, graded


def submit_session(
    db: AuthDatabase, user_id: str, session_id: str, answers: list[QuizAnswer],
) -> SubmittedUnitQuizSession:
    session = db.execute(
        """
        SELECT submitted_at FROM unit_quiz_sessions
        WHERE session_id = %s AND user_id = %s
        FOR NO KEY UPDATE
        """,
        (session_id, user_id),
    ).fetchone()
    if session is None:
        raise ApiError(404, "NOT_FOUND", "회차를 찾을 수 없습니다.")
    if session["submitted_at"] is not None:
        raise ApiError(409, "ALREADY_SUBMITTED", "이미 제출한 회차입니다.")

    questions = {
        question["question_id"]: question
        for question in db.execute(
            """
            SELECT q.question_id, q.question_type, q.max_score, q.choices, q.correct_choice, q.rubric
            FROM unit_quiz_session_items i JOIN questions q USING (question_id)
            WHERE i.session_id = %s
            """,
            (session_id,),
        ).fetchall()
    }
    validate_answers(answers, questions)
    attempts = []
    for answer in answers:
        question = questions[answer.questionId]
        text = None
        graded_items = None
        if answer.answer is not None:
            text = answer.answer.strip()
            score, graded = grade_essay(text, question)
            graded_items = Jsonb(graded)
        else:
            score = Decimal(int(answer.chosenChoice == question["correct_choice"]))
        attempts.append((
            f"att-{token_hex(16)}", session_id, answer.questionId, user_id,
            text, answer.chosenChoice, score, question["max_score"], score, graded_items,
        ))

    submitted = db.execute(
        """
        UPDATE unit_quiz_sessions SET submitted_at = clock_timestamp()
        WHERE session_id = %s RETURNING submitted_at
        """,
        (session_id,),
    ).fetchone()
    if attempts:
        with db.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO quiz_attempts (
                    attempt_id, session_id, question_id, user_id, answer, chosen_choice,
                    total_score, max_score, final_score, graded_items, status, submitted_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'graded', %s)
                """,
                [(*attempt, submitted["submitted_at"]) for attempt in attempts],
            )

    result = read_session(db, user_id, session_id)
    if not isinstance(result, SubmittedUnitQuizSession):
        raise RuntimeError("Saved quiz submission did not produce a submitted session")
    db.commit()
    return result
