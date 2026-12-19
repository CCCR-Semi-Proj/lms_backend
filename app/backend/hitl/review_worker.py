import argparse
import re
from decimal import Decimal
from time import sleep
from typing import Annotated

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field, StringConstraints, TypeAdapter, ValidationError

from app.backend.assessment.submission import normalize_for_grading
from app.backend.auth.accounts import AuthDatabase, use_auth_schema
from app.backend.hitl.resume import ResumeDataError, resume_appeal, resume_block_report
from app.backend.hitl.schemas import AIReviewItem

SENTENCE_BREAK = re.compile(r"(?<=[.!?。！？])\s+|\n+")
Keyword = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PositivePoints = Annotated[Decimal, Field(gt=0)]


class ReviewCriterion(BaseModel):
    rubricId: Keyword
    points: PositivePoints
    lenient: list[Keyword] = Field(default_factory=list)


class OriginalCriterion(BaseModel):
    rubricId: Keyword
    criterion: str
    points: PositivePoints
    earned: Annotated[Decimal, Field(ge=0)]


REVIEW_RUBRIC = TypeAdapter(list[ReviewCriterion])
ORIGINAL_GRADES = TypeAdapter(list[OriginalCriterion])


class ReviewDataError(ValueError):
    pass


def recommend_scores(appeal: dict) -> tuple[Decimal, list[AIReviewItem]]:
    try:
        rubric = REVIEW_RUBRIC.validate_python(appeal["rubric"])
        graded = ORIGINAL_GRADES.validate_python(appeal["graded_items"])
    except ValidationError:
        raise ReviewDataError("invalid_rubric_or_grades") from None

    criteria = {item.rubricId: item for item in rubric}
    original = {item.rubricId: item for item in graded}
    if (
        len(criteria) != len(rubric)
        or len(original) != len(graded)
        or criteria.keys() != original.keys()
        or sum(item.points for item in graded) != appeal["max_score"]
        or sum(item.earned for item in graded) != appeal["total_score"]
        or any(item.points != criteria[item.rubricId].points or item.earned > item.points for item in graded)
    ):
        raise ReviewDataError("rubric_or_grade_mismatch")

    sentences = [(text, normalize_for_grading(text)) for text in SENTENCE_BREAK.split(appeal["answer"].strip())]
    items = []
    total = Decimal(0)
    for item in graded:
        keywords = [normalize_for_grading(term) for term in criteria[item.rubricId].lenient]
        if not all(keywords):
            raise ReviewDataError("invalid_review_keyword")

        match = next((text for text, normalized in sentences if any(term in normalized for term in keywords)), None)
        suggested = item.earned if match is None else item.points
        total += suggested
        if match is not None:
            rationale = "재평가 규칙에 해당하는 표현을 답안에서 확인했습니다."
        elif keywords:
            rationale = "재평가 규칙에 해당하는 추가 표현이 없어 최초 항목 점수를 제안합니다."
        else:
            rationale = "별도 재평가 규칙이 없어 최초 항목 점수를 제안합니다."
        items.append(AIReviewItem(
            rubricId=item.rubricId, criterion=item.criterion, points=item.points,
            originalEarned=item.earned, suggestedEarned=suggested, matchedSentence=match,
            source="수강생 답안", rationale=rationale,
        ))
    return total, items


def review_appeal(db: AuthDatabase, appeal_id: str, thread_id: str) -> None:
    appeal = db.execute(
        """
        SELECT p.status, a.answer, a.graded_items, a.total_score, a.max_score, q.rubric
        FROM appeals p
        JOIN quiz_attempts a ON a.attempt_id = p.attempt_id
        JOIN questions q ON q.question_id = a.question_id
        WHERE p.appeal_id = %s AND p.thread_id = %s AND q.question_type = 'essay'
        FOR NO KEY UPDATE OF p
        """,
        (appeal_id, thread_id),
    ).fetchone()
    if appeal is None:
        raise ReviewDataError("appeal_missing_or_mismatched")
    if appeal["status"] != "ai_reviewing":
        return
    if appeal["answer"] is None:
        raise ReviewDataError("essay_answer_missing")

    suggested_score, items = recommend_scores(appeal)
    db.execute(
        """
        UPDATE appeals SET ai_review_items = %s, ai_suggested_score = %s, status = 'pending_instructor'
        WHERE appeal_id = %s
        """,
        (Jsonb([item.model_dump(exclude_none=True) for item in items]), suggested_score, appeal_id),
    )


def process_next_hitl_job(db: AuthDatabase) -> bool:
    # Effects and their queue update share a transaction. A crash rolls both back.
    with db.transaction():
        use_auth_schema(db)
        job = db.execute(
            """
            SELECT job_type, subject_id, thread_id, payload, request_id FROM workflow_jobs
            WHERE job_type IN ('review_appeal', 'resume_appeal', 'resume_block_report')
                AND status IN ('queued', 'retryable_failed')
                AND (next_retry_at IS NULL OR next_retry_at <= now())
            ORDER BY created_at, subject_id
            LIMIT 1 FOR UPDATE SKIP LOCKED
            """,
        ).fetchone()
        if job is None:
            return False

        data_error = None
        try:
            with db.transaction():
                if job["job_type"] == "review_appeal":
                    review_appeal(db, job["subject_id"], job["thread_id"])
                elif job["job_type"] == "resume_appeal":
                    resume_appeal(db, job)
                else:
                    resume_block_report(db, job)
        except (ReviewDataError, ResumeDataError) as exc:
            data_error = str(exc)

        db.execute(
            """
            UPDATE workflow_jobs SET status = %s, attempts = attempts + 1, last_error = %s,
                next_retry_at = NULL, lease_until = NULL, updated_at = clock_timestamp()
            WHERE job_type = %s AND subject_id = %s
            """,
            ("needs_check" if data_error else "succeeded", data_error, job["job_type"], job["subject_id"]),
        )
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Process queued appeal reviews and instructor decisions.")
    parser.add_argument("--once", action="store_true", help="Drain currently available jobs and exit.")
    args = parser.parse_args()
    with psycopg.connect(autocommit=True, row_factory=dict_row, connect_timeout=5) as db:
        try:
            while True:
                if not process_next_hitl_job(db):
                    if args.once:
                        return
                    sleep(1)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
