from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field


class SourceRef(BaseModel):
    docId: str
    docVersion: int
    unitId: str
    chunkNo: int
    excerpt: str


class PublicRubricItem(BaseModel):
    rubricId: str
    criterion: str
    points: float


class QuestionBase(BaseModel):
    id: str
    unitId: str
    unitTitle: str
    prompt: str
    difficulty: Literal["easy", "medium", "hard"] | None = None
    maxScore: float
    sourceRefs: list[SourceRef]


class McqQuestion(QuestionBase):
    questionType: Literal["mcq"]
    choices: list[str]


class EssayQuestion(QuestionBase):
    questionType: Literal["essay"]
    rubric: list[PublicRubricItem]


class UnitQuizSessionItem(BaseModel):
    position: int
    question: Annotated[McqQuestion | EssayQuestion, Field(discriminator="questionType")]


class UnitQuizSession(BaseModel):
    id: str
    courseId: str
    unitId: str
    unitTitle: str
    roundNo: int
    startedAt: datetime
    items: list[UnitQuizSessionItem]
