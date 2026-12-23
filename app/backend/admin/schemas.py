from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictBool, StringConstraints, field_validator, model_validator, with_config
from typing_extensions import TypedDict

from app.backend.auth.accounts import User, UserRole
from app.backend.learning.schemas import SectionDetail

RequiredText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\x00]+$")
]
SummaryText = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[^\x00]*$")]


class CreateUnit(BaseModel):
    courseId: RequiredText
    title: RequiredText
    summary: SummaryText | None = None
    sortOrder: Annotated[int, Field(strict=True, ge=1, le=2_147_483_647)]


@with_config(ConfigDict(extra="forbid"))
class UpdateUnit(TypedDict, total=False):
    title: RequiredText
    summary: SummaryText


class AdminUnit(BaseModel):
    id: str
    courseId: str
    sortOrder: int
    title: str
    summary: str
    sectionCount: int
    docCount: int
    questionCount: int
    isActive: bool


class AdminQuestion(BaseModel):
    id: str
    questionType: Literal["mcq", "essay"]
    prompt: str
    difficulty: Literal["easy", "medium", "hard"] | None
    isActive: bool
    maxScore: float


class AdminQuestionDetail(AdminQuestion):
    choices: list[str] | None
    correctChoice: int | None
    explanation: str | None
    rubric: list[JsonValue] | None


class ContentDocument(BaseModel):
    docId: str
    fileName: str
    title: str
    courseId: str
    unitId: str
    unitTitle: str
    version: int
    s3Key: str
    status: Literal["uploaded", "pending", "processing", "completed", "failed"]
    chunkCount: int
    error: str | None = None
    attempts: int
    updatedAt: datetime


class RegisterContent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fileName: SummaryText = ""
    title: SummaryText | None = None
    unitId: RequiredText
    body: Annotated[str, StringConstraints(max_length=500_000, pattern=r"^[^\x00]*$")]


class AdminUser(User):
    active: bool
    lastLoginAt: datetime | None = None


class CreateUser(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200, pattern=r"^[^\x00]+$")]
    email: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=254, pattern=r"^[^\s@\x00]+@[^\s@\x00]+\.[^\s@\x00]+$")]
    password: Annotated[str, StringConstraints(min_length=1, max_length=1024, pattern=r"^[^\x00]+$")]
    role: Literal["learner", "instructor"]
    courseIds: list[RequiredText] = Field(default_factory=list)


@with_config(ConfigDict(extra="forbid"))
class UpdateUser(TypedDict, total=False):
    active: StrictBool
    courseIds: list[RequiredText]


class RolePermission(BaseModel):
    role: UserRole
    apis: list[str]
    mcpTools: list[str]


ModelFeature = Literal["tutor", "tutor_rewrite", "tutor_rerank", "grader", "fp_judge", "quiz_gen"]


class ModelAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: ModelFeature
    model: RequiredText


class FeatureModel(BaseModel):
    feature: ModelFeature
    label: str
    model: RequiredText | None


class AvailableModel(BaseModel):
    id: str
    provider: str
    inputPer1k: float
    outputPer1k: float


class ModelSettings(BaseModel):
    configVersion: int
    features: list[FeatureModel]
    availableModels: list[AvailableModel]
    perLearnerDailyTokenLimit: int
    dailyBudgetUsd: float
    todaySpendUsd: float


@with_config(ConfigDict(extra="forbid"))
class UpdateModelSettings(TypedDict, total=False):
    features: list[ModelAssignment]
    perLearnerDailyTokenLimit: Annotated[int, Field(strict=True, ge=0, le=2_147_483_647)]


@with_config(ConfigDict(extra="forbid"))
class UpdateHarnessRule(TypedDict, total=False):
    enabled: StrictBool
    thresholdValue: Annotated[float, Field(strict=True, allow_inf_nan=False)]


class HarnessThreshold(BaseModel):
    label: str
    value: float


class HarnessRuleSettings(BaseModel):
    version: int
    stage: Literal["pre", "post", "limit"]
    name: str
    description: str
    enabled: bool
    threshold: HarnessThreshold | None = None
    updatedAt: datetime
    updatedBy: str


class HarnessRule(HarnessRuleSettings):
    id: str
    blockCount: int
    falsePositiveCount: int
    confirmedFalsePositives: int


class HarnessRuleVersion(HarnessRuleSettings):
    ruleId: str


class RecentFalsePositiveReport(BaseModel):
    reportId: str
    question: str
    decidedAt: datetime


class RuleReviewItem(BaseModel):
    ruleId: str
    ruleName: str
    confirmedFalsePositives: int
    recentReports: list[RecentFalsePositiveReport]


class SecurityIncident(BaseModel):
    id: str
    eventId: str | None = None
    type: Literal["prompt_injection", "pii_leak", "system_anomaly"]
    severity: str
    userId: str | None = None
    summary: str
    request_id: str
    status: Literal["open", "investigating", "resolved"]
    createdAt: datetime


class AuditResume(BaseModel):
    action: str
    thread_id: str
    subjectId: str


class AuditLog(BaseModel):
    id: str
    actorUserId: str | None = None
    actorName: str
    actorRole: Literal["learner", "instructor", "admin", "system", "agent"]
    action: str
    targetType: str | None = None
    targetId: str | None = None
    before: JsonValue = None
    after: JsonValue = None
    request_id: str
    trace_id: str | None = None
    thread_id: str | None = None
    exam_session_id: str | None = None
    approval_id: str | None = None
    approvalType: Literal["appeal", "block_report"] | None = None
    resume: AuditResume | None = None
    createdAt: datetime


class SectionInput(BaseModel):
    key: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255, pattern=r"^[^\x00]+$")]
    title: RequiredText
    kind: Literal["lesson", "lab", "reference"]
    body: Annotated[str, StringConstraints(max_length=50_000, pattern=r"^[^\x00]*$")]

    @field_validator("body")
    @classmethod
    def body_is_not_blank(cls, body: str) -> str:
        if not body.strip():
            raise ValueError("Section body cannot be blank")
        return body


class AdminSection(SectionDetail):
    key: str


class ImportSections(BaseModel):
    sections: Annotated[list[SectionInput], Field(min_length=1)]


class ImportResult(BaseModel):
    created: int
    updated: int


class QuestionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: RequiredText
    question_type: Literal["mcq", "essay"]
    prompt: RequiredText
    difficulty: Literal["easy", "medium", "hard"] | None = None
    is_active: StrictBool = True
    max_score: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    explanation: str | None = None
    private_grading_material: JsonValue = None
    choices: list[RequiredText] | None = None
    correct_choice: Annotated[int, Field(strict=True, ge=0)] | None = None
    rubric: list[dict] | None = None
    source_refs: list[dict] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_question(self):
        from decimal import Decimal
        from app.backend.assessment.schemas import SourceRef
        from app.backend.assessment.submission import KEYWORD_RUBRIC

        for ref in self.source_refs:
            SourceRef.model_validate(ref)
        if self.question_type == "mcq":
            if (self.choices is None or len(self.choices) < 2 or self.correct_choice is None
                or self.correct_choice >= len(self.choices) or not self.explanation
                or self.rubric is not None or self.max_score != 1):
                raise ValueError("Invalid multiple-choice question")
        else:
            if self.choices is not None or self.correct_choice is not None or not self.rubric:
                raise ValueError("Invalid essay question")
            rubric = KEYWORD_RUBRIC.validate_python(self.rubric)
            if len({r.rubricId for r in rubric}) != len(rubric) or sum(r.points for r in rubric) != Decimal(str(self.max_score)):
                raise ValueError("Invalid rubric points or duplicate rubric ID")
        return self
