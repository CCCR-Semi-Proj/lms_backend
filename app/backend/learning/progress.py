from datetime import datetime, timedelta, timezone

from app.backend.auth.accounts import AuthDatabase
from app.backend.learning.schemas import CoachSuggestion, ProgressReport, UnitProgress, UnitSummary

KOREA_TIME = timezone(timedelta(hours=9))
ONE_DAY = timedelta(days=1)
WEAK_ACCURACY = 0.7  # 단원 문제 정답률이 이보다 낮으면 약점 단원


def read_quiz_stats(db: AuthDatabase, user_id: str, course_id: str) -> dict:
    rows = db.execute(
        """
        SELECT sessions.unit_id,
            count(DISTINCT sessions.session_id) FILTER (WHERE sessions.submitted_at IS NOT NULL) AS rounds,
            avg(attempts.final_score / attempts.max_score) AS accuracy
        FROM unit_quiz_sessions sessions
        JOIN units ON units.unit_id = sessions.unit_id
        LEFT JOIN quiz_attempts attempts
            ON attempts.session_id = sessions.session_id AND attempts.user_id = sessions.user_id
        WHERE sessions.user_id = %s AND units.course_id = %s AND units.is_active
        GROUP BY GROUPING SETS ((sessions.unit_id), ())
        """,
        (user_id, course_id),
    ).fetchall()
    return {row["unit_id"]: row for row in rows}


def study_streak(db: AuthDatabase, user_id: str, course_id: str, now: datetime) -> int:
    rows = db.execute(
        """
        SELECT (completions.completed_at AT TIME ZONE 'Asia/Seoul')::date AS day
        FROM section_completions completions
        JOIN sections ON sections.section_id = completions.section_id
        JOIN units ON units.unit_id = sections.unit_id
        WHERE completions.user_id = %s AND units.course_id = %s
        UNION
        SELECT (attempts.submitted_at AT TIME ZONE 'Asia/Seoul')::date AS day
        FROM quiz_attempts attempts
        JOIN unit_quiz_sessions sessions ON sessions.session_id = attempts.session_id
        JOIN units ON units.unit_id = sessions.unit_id
        WHERE attempts.user_id = %s AND units.course_id = %s
        """,
        (user_id, course_id, user_id, course_id),
    ).fetchall()
    activity_days = {row["day"] for row in rows}
    day = now.astimezone(KOREA_TIME).date()
    if day not in activity_days:
        day -= ONE_DAY

    streak = 0
    while day in activity_days:
        streak += 1
        day -= ONE_DAY
    return streak


def coach_suggestions(units: list[UnitProgress], weak_units: list[UnitProgress]) -> list[CoachSuggestion]:
    suggestions = [
        CoachSuggestion(
            id=f"c-review-{unit.unitId}", unitId=unit.unitId, title=f"「{unit.title}」 복습 추천",
            detail=f"단원 문제 정답률 {unit.quizAccuracy:.0%}. 틀린 문제의 해설과 채점 근거를 다시 살펴보세요.",
        )
        for unit in weak_units
    ]
    next_unit = next((unit for unit in units if not unit.completed), None)
    if next_unit is not None:
        suggestions.append(CoachSuggestion(
            id="c-next", unitId=next_unit.unitId, title=f"다음 학습: 「{next_unit.title}」",
            detail=f"진도 {next_unit.progressRate:.0%}. 이 단원을 완료하면 해당 범위에서 문제가 출제됩니다.",
        ))
    return suggestions


def build_progress(
    db: AuthDatabase, user_id: str, course_id: str, summaries: list[UnitSummary],
) -> ProgressReport:
    stats = read_quiz_stats(db, user_id, course_id)
    units = []
    for summary in summaries:
        quiz = stats.get(summary.id, {})
        units.append(UnitProgress(
            unitId=summary.id, title=summary.title, sortOrder=summary.sortOrder,
            progressRate=len(summary.completedSectionIds) / summary.sectionCount if summary.sectionCount else 0,
            quizAccuracy=quiz.get("accuracy"), quizAttempts=quiz.get("rounds", 0), completed=summary.completed,
        ))

    weak_units = [unit for unit in units if unit.quizAccuracy is not None and unit.quizAccuracy < WEAK_ACCURACY]
    section_count = sum(summary.sectionCount for summary in summaries)
    completed_sections = sum(len(summary.completedSectionIds) for summary in summaries)
    now = datetime.now(timezone.utc)
    return ProgressReport(
        userId=user_id, courseId=course_id,
        overallProgress=completed_sections / section_count if section_count else 0,
        completedUnits=sum(unit.completed for unit in units), totalUnits=len(units),
        quizAccuracy=stats[None]["accuracy"], studyStreakDays=study_streak(db, user_id, course_id, now),
        units=units, weakUnitIds=[unit.unitId for unit in weak_units],
        coach=coach_suggestions(units, weak_units), updatedAt=now,
    )
