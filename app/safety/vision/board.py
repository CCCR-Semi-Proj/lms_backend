from app.backend.auth.accounts import AuthDatabase
from app.safety.vision.schemas import VisionAlarm, VisionBoard, VisionCandidate, VisionCourseBoard
from app.safety.vision.state import REFRESH_SECONDS, STATE_LABELS

AWAY_ALARM_THRESHOLD = 2


def read_vision_board(db: AuthDatabase) -> VisionBoard:
    rows = db.execute(
        """
        SELECT c.course_id AS "courseId", c.title AS "courseTitle", live.exam_session_id,
            live.user_id AS "userId", u.name AS "learnerName", coalesce(live.board_state, 'active') AS state,
            least(coalesce(live.ui_heartbeat_at, live.opened_at), coalesce(live.inference_heartbeat_at, live.opened_at))
                AS "lastHeartbeatAt",
            coalesce(live.last_inference_at, live.opened_at) AS "lastInferenceAt",
            coalesce(live.model_version, '') AS "modelVersion", coalesce(live.fps, 0) AS fps, live.confidence
        FROM courses c
        LEFT JOIN (
            SELECT v.exam_session_id, v.board_state, v.opened_at, v.ui_heartbeat_at, v.inference_heartbeat_at,
                v.last_inference_at, v.model_version, v.fps, v.confidence, e.course_id, e.user_id
            FROM vision_sessions v JOIN exam_sessions e USING (exam_session_id)
            WHERE v.closed_at IS NULL AND e.status = 'in_progress'
        ) live ON live.course_id = c.course_id
        LEFT JOIN users u ON u.user_id = live.user_id
        ORDER BY c.course_id, u.name, live.exam_session_id
        """
    ).fetchall()
    boards = {}
    for row in rows:
        course_id = row["courseId"]
        if course_id not in boards:
            boards[course_id] = VisionCourseBoard(
                courseId=course_id, courseTitle=row["courseTitle"], candidates=[],
                counts=dict.fromkeys(STATE_LABELS, 0),
                alarm=VisionAlarm(threshold=AWAY_ALARM_THRESHOLD, triggered=False, channel="외부 알림 미연동"),
            )
        if row["exam_session_id"] is not None:
            state = row["state"]
            candidate = VisionCandidate.model_validate({
                **{key: value for key, value in row.items() if value is not None},
                "stateLabel": STATE_LABELS[state],
            })
            course = boards[course_id]
            course.candidates.append(candidate)
            course.counts[candidate.state] += 1

    for course in boards.values():
        course.alarm.triggered = course.counts["away"] >= course.alarm.threshold

    events = db.execute(
        """
        SELECT v.event_id AS id, v.exam_session_id, u.name AS "learnerName",
            e.course_id AS "courseId", v.from_state AS "from", v.to_state AS "to", v.created_at AS "createdAt"
        FROM vision_board_events v
        JOIN exam_sessions e USING (exam_session_id)
        JOIN users u ON u.user_id = e.user_id
        ORDER BY v.created_at DESC, v.event_id DESC
        LIMIT 30
        """
    ).fetchall()
    now = db.execute("SELECT clock_timestamp() AS generated_at").fetchone()["generated_at"]
    return VisionBoard.model_validate({
        "generatedAt": now, "refreshSec": REFRESH_SECONDS, "courses": list(boards.values()), "events": events, "models": [],
    })
