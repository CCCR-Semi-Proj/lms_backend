from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from psycopg import Connection

from app.backend.learning.schemas import CourseCreate, ExampleCourse
from app.database import get_db

router = APIRouter(tags=["course examples"])
Database = Annotated[Connection, Depends(get_db)]


@router.get("/examples/courses", response_model=list[ExampleCourse])
def list_example_courses(db: Database):
    rows = db.execute("SELECT id, title FROM courses ORDER BY id")
    return [dict(row) for row in rows]


@router.get("/courses/{course_id}", response_model=ExampleCourse)
def get_course(course_id: int, db: Database):
    row = db.execute("SELECT id, title FROM courses WHERE id = %s", (course_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="강의를 찾을 수 없습니다.")
    return dict(row)


@router.post("/courses", status_code=201, response_model=ExampleCourse)
def create_course(course: CourseCreate, db: Database):
    return db.execute(
        "INSERT INTO courses (title) VALUES (%s) RETURNING id, title", (course.title,)
    ).fetchone()
