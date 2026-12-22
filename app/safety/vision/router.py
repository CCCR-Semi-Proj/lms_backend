from fastapi import APIRouter, Request

from app.backend.assessment.expiry import expire_overdue_exams
from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError, ApiErrorBody, ApiRoute
from app.backend.learning.router import Learner, reject_unenrolled
from app.safety.vision.schemas import VisionEventReceipt, VisionMessage

router = APIRouter(
    prefix="/vision",
    tags=["vision"],
    route_class=ApiRoute,
    responses={401: {"model": ApiErrorBody}, 403: {"model": ApiErrorBody}, 409: {"model": ApiErrorBody}},
)


def closed_session() -> ApiError:
    return ApiError(409, "SESSION_CLOSED", "진행 중인 응시 세션이 아닙니다.")


@router.post("/events", response_model=VisionEventReceipt)
def receive_vision_event(body: VisionMessage, learner: Learner, db: AuthDatabase, request: Request) -> VisionEventReceipt:
    expire_overdue_exams(db, learner.id)
    exam = db.execute(
        """
        SELECT course_id, status FROM exam_sessions
        WHERE exam_session_id = %s AND user_id = %s
        FOR SHARE
        """,
        (body.exam_session_id, learner.id),
    ).fetchone()
    if exam is None or exam["status"] != "in_progress":
        db.commit()  # 방금 시간이 끝나 닫았을 수 있다. 오류 응답은 트랜잭션을 되돌리므로 먼저 저장한다
        raise closed_session()
    request.state.exam_session_id = body.exam_session_id
    membership = db.execute(
        "SELECT 1 FROM course_memberships WHERE user_id = %s AND course_id = %s FOR KEY SHARE",
        (learner.id, exam["course_id"]),
    ).fetchone()
    if membership is None:
        reject_unenrolled(db, learner, request, "course", exam["course_id"])

    session = db.execute(
        """
        SELECT closed_at, client_state, state_changed_at, last_sent_at, last_inference_at, last_inference_received_at
        FROM vision_sessions WHERE exam_session_id = %s
        FOR NO KEY UPDATE
        """,
        (body.exam_session_id,),
    ).fetchone()
    if session is None or session["closed_at"] is not None:
        raise closed_session()
    received_at = db.execute("SELECT clock_timestamp() AS received_at").fetchone()["received_at"]

    if body.source == "exam_ui":
        db.execute(
            "UPDATE vision_sessions SET ui_heartbeat_at = %s WHERE exam_session_id = %s",
            (received_at, body.exam_session_id),
        )
        accepted = True
    elif session["last_sent_at"] is not None and body.sentAt <= session["last_sent_at"]:
        db.execute(
            "UPDATE vision_sessions SET inference_heartbeat_at = %s WHERE exam_session_id = %s",
            (received_at, body.exam_session_id),
        )
        accepted = False
    else:
        state_changed_at = session["state_changed_at"]
        if state_changed_at is None or body.state != session["client_state"]:
            state_changed_at = received_at

        inference_received_at = session["last_inference_received_at"]
        if (
            body.state != "camera_error"
            and body.lastInferenceAt is not None
            and (session["last_inference_at"] is None or body.lastInferenceAt > session["last_inference_at"])
        ):
            inference_received_at = received_at

        db.execute(
            """
            UPDATE vision_sessions
            SET inference_heartbeat_at = %s, last_sent_at = %s, client_state = %s,
                state_since = %s, state_changed_at = %s, model_version = %s, fps = %s, confidence = %s,
                last_inference_at = greatest(last_inference_at, %s), last_inference_received_at = %s
            WHERE exam_session_id = %s
            """,
            (
                received_at, body.sentAt, body.state, body.stateSince, state_changed_at,
                body.modelVersion, body.fps, body.confidence, body.lastInferenceAt, inference_received_at,
                body.exam_session_id,
            ),
        )
        accepted = True
    db.commit()
    return VisionEventReceipt(accepted=accepted)
