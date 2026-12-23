"""승인 작업 워커.

이의신청(review_appeal, resume_appeal)과 차단 신고(classify_block_report, resume_block_report)는
각각의 LangGraph 그래프(app.ai.appeal.graph, app.ai.fp_judge.graph)를 진행시킨다.
오탐으로 확정된 신고의 답변 재생성(rerun_block_report)은 app.ai.fp_judge.rerun_job이 처리한다.
"""

import argparse
import logging
from time import sleep

import psycopg
from psycopg.rows import dict_row

from app.ai.appeal.graph import AppealRuntime, run_appeal_job
from app.ai.fp_judge.graph import ReportRuntime, run_report_job
from app.ai.fp_judge.rerun_job import RERUN_JOB_TYPE, rerun_tutor, run_rerun_job
from app.ai.hitl import ReviewUnavailable
from app.ai.tutor.runtime import TutorRuntime, get_tutor_runtime
from app.backend.auth.accounts import AuthDatabase, use_auth_schema
from app.backend.hitl.resume import ResumeDataError
from app.backend.hitl.rule_review import ReviewDataError

LOG = logging.getLogger(__name__)
# 이 횟수만큼 실패하면 LLM을 포기하고 규칙으로 제안한다
LLM_ATTEMPTS = 3
# 그 밖의 실패(DB, MCP)가 이 횟수를 넘으면 사람이 확인하게 둔다
MAX_ATTEMPTS = 6
RETRY_SECONDS = 20


def process_next_hitl_job(
    db: AuthDatabase, runtime: AppealRuntime | None = None, report_runtime: ReportRuntime | None = None,
    tutor_runtime: TutorRuntime | None = None,
) -> bool:
    # 작업 행의 잠금을 처리 내내 쥔다. 같은 작업(thread_id)을 두 워커가 동시에 진행하지 않고,
    # 워커가 죽으면 잠금이 풀려 다른 파드가 체크포인트에서 이어 간다. 업무 데이터는 그래프의 노드가 따로 저장한다.
    with db.transaction():
        use_auth_schema(db)
        job = db.execute(
            """
            SELECT job_type, subject_id, thread_id, payload, request_id, attempts FROM workflow_jobs
            WHERE job_type IN ('review_appeal', 'resume_appeal', 'classify_block_report', 'resume_block_report',
                'rerun_block_report')
                AND status IN ('queued', 'retryable_failed')
                AND (next_retry_at IS NULL OR next_retry_at <= now())
            ORDER BY created_at, subject_id
            LIMIT 1 FOR UPDATE SKIP LOCKED
            """,
        ).fetchone()
        if job is None:
            return False

        status, error, retry_after, counted = "succeeded", None, None, 1
        try:
            allow_fallback = job["attempts"] + 1 >= LLM_ATTEMPTS
            if job["job_type"] == RERUN_JOB_TYPE:
                outcome = run_rerun_job(job, tutor=rerun_tutor(tutor_runtime or get_tutor_runtime()))
                counted = int(outcome.counts_as_attempt)  # 시험 중이라 미룬 건은 실패가 아니라서 세지 않는다
            elif job["job_type"] in ("classify_block_report", "resume_block_report"):
                run_report_job(job, runtime=report_runtime or ReportRuntime(), allow_fallback=allow_fallback)
            else:
                run_appeal_job(job, runtime=runtime or AppealRuntime(), allow_fallback=allow_fallback)
        except (ReviewDataError, ResumeDataError) as exc:
            status, error = "needs_check", str(exc)
        except Exception as exc:
            attempts = job["attempts"] + 1
            status = "retryable_failed" if attempts < MAX_ATTEMPTS else "needs_check"
            error = str(exc) if isinstance(exc, ReviewUnavailable) else type(exc).__name__
            retry_after = RETRY_SECONDS * attempts if status == "retryable_failed" else None
            LOG.warning("%s %s failed: %s", job["job_type"], job["subject_id"], error)

        db.execute(
            """
            UPDATE workflow_jobs SET status = %s, attempts = attempts + %s, last_error = %s,
                next_retry_at = clock_timestamp() + make_interval(secs => %s), lease_until = NULL,
                updated_at = clock_timestamp()
            WHERE job_type = %s AND subject_id = %s
            """,
            (status, counted, error, retry_after, job["job_type"], job["subject_id"]),
        )
        return True


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Process queued appeal reviews and instructor decisions.")
    parser.add_argument("--once", action="store_true", help="Drain currently available jobs and exit.")
    args = parser.parse_args()
    with psycopg.connect(autocommit=True, row_factory=dict_row, connect_timeout=5) as db:
        try:
            while True:
                if not process_next_hitl_job(db):
                    if args.once:
                        return
                    sleep(1)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
