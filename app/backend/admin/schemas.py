from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

from app.backend.learning.schemas import SectionDetail

RequiredText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\x00]+$")
]


class CreateUnit(BaseModel):
    courseId: RequiredText
    title: RequiredText
    summary: Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[^\x00]*$")] | None = None
    sortOrder: Annotated[int, Field(strict=True, ge=1, le=2_147_483_647)]


class AdminUnit(BaseModel):
    id: str
    courseId: str
    sortOrder: int
    title: str
    summary: str
    sectionCount: int
    docCount: int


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
