from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CourseCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=150)


class ExampleCourse(CourseCreate):
    id: int


class Course(BaseModel):
    id: str
    title: str


class UnitSummary(BaseModel):
    id: str
    courseId: str
    sortOrder: int
    title: str
    summary: str | None
    sectionCount: int
    completedSectionIds: list[str]
    completed: bool


class SectionDetail(BaseModel):
    id: str
    sortOrder: int
    kind: Literal["lesson", "lab", "reference"]
    title: str
    body: str


class UnitDetail(UnitSummary):
    sections: list[SectionDetail]


class UnitProgress(BaseModel):
    unitId: str
    title: str
    sortOrder: int
    progressRate: float
    quizAccuracy: float | None
    quizAttempts: int
    completed: bool


class CoachSuggestion(BaseModel):
    id: str
    unitId: str
    title: str
    detail: str


class ProgressReport(BaseModel):
    userId: str
    courseId: str
    overallProgress: float
    completedUnits: int
    totalUnits: int
    quizAccuracy: float | None
    studyStreakDays: int
    units: list[UnitProgress]
    weakUnitIds: list[str]
    coach: list[CoachSuggestion]
    updatedAt: datetime
