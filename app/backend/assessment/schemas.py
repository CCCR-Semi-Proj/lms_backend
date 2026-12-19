from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StrictInt, StringConstraints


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


class QuizSessionInfo(BaseModel):
    id: str
    unitId: str
    unitTitle: str
    roundNo: int
    startedAt: datetime


class UnitQuizSession(QuizSessionInfo):
    courseId: str
    items: list[UnitQuizSessionItem]


class QuizSessionSummary(QuizSessionInfo):
    itemCount: int
    submittedAt: datetime | None = None
    accuracy: float | None = None


class ReviewedMcqQuestion(McqQuestion):
    correctChoice: int
    explanation: str


ReviewedQuestion = Annotated[ReviewedMcqQuestion | EssayQuestion, Field(discriminator="questionType")]


class ReviewedQuizSessionItem(BaseModel):
    position: int
    question: ReviewedQuestion


class GradeEvidence(BaseModel):
    source: str
    answerSentence: str | None = None


class GradedItem(PublicRubricItem):
    earned: float
    rationale: str
    evidence: GradeEvidence | None = None


class QuizAttempt(BaseModel):
    id: str
    sessionId: str
    userId: str
    question: ReviewedQuestion
    answer: str | None = None
    chosenChoice: int | None = None
    gradedItems: list[GradedItem] | None = None
    totalScore: float
    maxScore: float
    finalScore: float
    status: Literal["graded", "appealed", "corrected", "maintained"]
    appealId: str | None = None
    submittedAt: datetime


class McqResult(BaseModel):
    total: int
    correct: int


class EssayResult(BaseModel):
    total: int
    score: float
    maxScore: float


class QuizResult(BaseModel):
    mcq: McqResult
    essay: EssayResult
    answered: int
    accuracy: float


class SubmittedUnitQuizSession(QuizSessionInfo):
    courseId: str
    items: list[ReviewedQuizSessionItem]
    submittedAt: datetime
    attempts: list[QuizAttempt]
    result: QuizResult


class QuizAnswer(BaseModel):
    questionId: str
    chosenChoice: StrictInt | None = None
    answer: Annotated[str, StringConstraints(pattern=r"^[^\x00]*$")] | None = None


class SubmitQuiz(BaseModel):
    answers: list[QuizAnswer] = Field(default_factory=list)
