"""모의시험 시간 제한. 시험 시간이 끝나면 서버가 세션을 닫는다.

정상 흐름에서는 화면이 시간이 끝나는 순간 그때까지의 답안을 자동 제출한다. 그 요청이 네트워크 때문에 조금 늦게
도착해도 받을 수 있도록 SUBMIT_GRACE만큼 기다린다. 그 뒤에도 제출이 없으면(탭 종료, 연결 끊김) 세션을 expired로
바꾸고 비전 세션을 닫는다. 이렇게 닫은 시험은 상태판에서 빠지고, 튜터는 더 이상 시험 모드로 보지 않는다.

닫는 시점은 요청이 들어올 때(시험 조회·시작·제출, 튜터 질문, 비전 수신)와 비전 작업자의 주기 점검이다.
"""

from datetime import timedelta

from psycopg import Connection

EXAM_DURATION = timedelta(minutes=20)
SUBMIT_GRACE = timedelta(seconds=30)


def expire_overdue_exams(db: Connection, user_id: str | None = None) -> list[str]:
    """제출 유예까지 지난 진행 중 시험을 닫고 닫은 세션 ID를 돌려준다. user_id가 없으면 전체를 점검한다.

    제출 요청이 세션을 잠그고 있으면 끝날 때까지 기다린 뒤 상태를 다시 확인하므로, 같은 시험을 제출과 만료가
    둘 다 처리하지 않는다. 호출한 쪽의 트랜잭션 안에서 실행한다.
    """
    rows = db.execute(
        """
        WITH expired AS (
            UPDATE exam_sessions SET status = 'expired'
            WHERE status = 'in_progress' AND ends_at + %s <= clock_timestamp()
                AND (%s::text IS NULL OR user_id = %s)
            RETURNING exam_session_id, started_at, ends_at
        )
        INSERT INTO vision_sessions (exam_session_id, opened_at, closed_at)
        SELECT exam_session_id, started_at, ends_at FROM expired
        ON CONFLICT (exam_session_id) DO UPDATE SET closed_at = coalesce(
            vision_sessions.closed_at, greatest(vision_sessions.opened_at, EXCLUDED.closed_at)
        )
        RETURNING exam_session_id
        """,
        (SUBMIT_GRACE, user_id, user_id),
    ).fetchall()
    closed = [row["exam_session_id"] if isinstance(row, dict) else row[0] for row in rows]
    if closed:
        from app.ai.fp_judge.rerun_job import enqueue_reruns_for_expired  # 순환 import를 피하려고 여기서 불러온다

        enqueue_reruns_for_expired(db, closed)
    return closed
