from datetime import datetime, timedelta
from secrets import token_hex

from app.backend.assessment.expiry import expire_overdue_exams
from app.backend.auth.accounts import AuthDatabase, use_auth_schema
from app.safety.vision.schemas import BoardState

REFRESH_SECONDS = 5
DISCONNECT_AFTER = timedelta(seconds=30)
INFERENCE_STALE_AFTER = timedelta(seconds=15)
AWAY_AFTER = timedelta(seconds=7)
STATE_LABELS: dict[BoardState, str] = {
    "active": "응시 중",
    "away": "자리 비움",
    "camera_error": "카메라 오류",
    "inference_error": "추론 장애",
    "disconnected": "연결 끊김",
}


def classify_state(session: dict, now: datetime) -> BoardState:
    opened_at = session["opened_at"]
    oldest_heartbeat = min(
        session["ui_heartbeat_at"] or opened_at,
        session["inference_heartbeat_at"] or opened_at,
    )
    if now - oldest_heartbeat > DISCONNECT_AFTER:
        return "disconnected"
    if session["client_state"] == "camera_error":
        return "camera_error"
    if now - (session["last_inference_received_at"] or opened_at) > INFERENCE_STALE_AFTER:
        return "inference_error"
    state_changed_at = session["state_changed_at"]
    if session["client_state"] == "absent" and state_changed_at is not None and now - state_changed_at >= AWAY_AFTER:
        return "away"
    return "active"


def update_board_states(db: AuthDatabase) -> int:
    with db.transaction():
        use_auth_schema(db)
        expire_overdue_exams(db)  # 시간이 끝난 시험은 상태판에서 뺀다
        sessions = db.execute(
            """
            SELECT v.exam_session_id, v.opened_at, v.board_state, v.client_state,
                v.ui_heartbeat_at, v.inference_heartbeat_at, v.last_inference_received_at, v.state_changed_at
            FROM vision_sessions v
            JOIN exam_sessions e ON e.exam_session_id = v.exam_session_id
            WHERE v.closed_at IS NULL AND e.status = 'in_progress'
            ORDER BY v.exam_session_id
            FOR NO KEY UPDATE OF v SKIP LOCKED
            """
        ).fetchall()
        now = db.execute("SELECT clock_timestamp() AS current_time").fetchone()["current_time"]
        changes = 0
        for session in sessions:
            previous = session["board_state"]
            state = classify_state(session, now)
            if previous == state:
                continue
            exam_id = session["exam_session_id"]
            db.execute("UPDATE vision_sessions SET board_state = %s WHERE exam_session_id = %s", (state, exam_id))
            db.execute(
                """
                INSERT INTO vision_board_events (event_id, exam_session_id, from_state, to_state, created_at)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (f"vev-{token_hex(16)}", exam_id, previous, state, now),
            )
            changes += 1
        return changes
