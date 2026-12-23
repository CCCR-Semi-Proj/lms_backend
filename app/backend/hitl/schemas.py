from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

from app.backend.assessment.schemas import EssayQuestion, GradedItem, PublicRubricItem


class CreateAppeal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attemptId: Annotated[str, StringConstraints(pattern=r"^[^\x00]+$")]
    reason: Annotated[str, StringConstraints(pattern=r"^[^\x00]*$")]


class AIReviewItem(PublicRubricItem):
    originalEarned: float
    suggestedEarned: float
    matchedSentence: str | None = None
    source: str
    rationale: str


class AIReview(BaseModel):
    items: list[AIReviewItem]
    suggestedScore: float


class AppealDecision(BaseModel):
    action: Literal["correct", "maintain"]
    decisionScore: float
    reason: str
    decidedBy: str
    decidedByName: str
    decidedAt: datetime


class WorkflowJob(BaseModel):
    jobType: Literal["resume_appeal", "resume_block_report", "rerun_block_report"]
    subjectId: str
    thread_id: str
    status: Literal["queued", "running", "succeeded", "retryable_failed", "needs_check"]
    attempts: int
    lastError: str | None = None
    createdAt: datetime
    updatedAt: datetime


class Appeal(BaseModel):
    id: str
    attemptId: str
    threadId: str
    userId: str
    userName: str
    courseId: str
    question: EssayQuestion
    answer: str
    gradedItems: list[GradedItem]
    originalScore: float
    finalScore: float
    reason: str
    status: Literal["ai_reviewing", "pending_instructor", "corrected", "maintained"]
    aiReview: AIReview | None = None
    decision: AppealDecision | None = None
    job: WorkflowJob | None = None
    createdAt: datetime


class DecideAppeal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["correct", "maintain"]
    finalScore: Decimal | None = None
    reason: Annotated[str, StringConstraints(pattern=r"^[^\x00]*$")]


class AppealDecisionAccepted(BaseModel):
    job: WorkflowJob
    item: Appeal
