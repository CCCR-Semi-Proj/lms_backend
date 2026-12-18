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
