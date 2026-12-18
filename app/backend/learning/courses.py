from psycopg import Connection
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.database import get_db
from app.backend.learning.schemas import Course, CourseCreate

router = APIRouter(prefix="/courses", tags=["courses"])
Database = Annotated[Connection, Depends(get_db)]


@router.get("", response_model=list[Course])
def list_courses(db: Database):
    rows = db.execute("SELECT id, title FROM courses ORDER BY id")
    return [dict(row) for row in rows]


@router.get("/{course_id}", response_model=Course)
def get_course(course_id: int, db: Database):
    row = db.execute("SELECT id, title FROM courses WHERE id = %s", (course_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="강의를 찾을 수 없습니다.")
    return dict(row)


@router.post("", status_code=201, response_model=Course)
def create_course(course: CourseCreate, db: Database):
    return db.execute(
        "INSERT INTO courses (title) VALUES (%s) RETURNING id, title", (course.title,)
    ).fetchone()
