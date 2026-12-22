"""키워드 규칙 재평가. LLM 재평가를 쓸 수 없을 때의 대체 수단이며, 채점 기준의 형식 검사도 여기서 한다."""

import re
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, TypeAdapter, ValidationError

from app.backend.assessment.submission import normalize_for_grading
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
