"""승인 대기(HITL) 그래프가 함께 쓰는 것: DB 연결, PostgreSQL 체크포인터, 작업 진행, 모델 호출 기록."""

from collections.abc import Iterator
from contextlib import contextmanager
from secrets import token_hex

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from psycopg import sql
from psycopg.rows import dict_row

from app.ai.tutor.litellm_aux import LiteLLMAuxModel
from app.ai.tutor.ports import AuxLLM, AuxReply
from app.backend.auth import accounts
from app.backend.hitl.resume import ResumeDataError


class ReviewUnavailable(RuntimeError):
    """지금은 AI 판단을 만들 수 없다. 작업을 잠시 뒤 다시 시도한다."""


def default_model(model_id: str) -> AuxLLM:
    return LiteLLMAuxModel(model_id, json_output=True)


@contextmanager
def database() -> Iterator[psycopg.Connection]:
    """노드 하나의 트랜잭션."""
    with psycopg.connect(row_factory=dict_row, connect_timeout=5) as db:
        accounts.use_auth_schema(db)
        yield db


@contextmanager
def checkpoint_saver() -> Iterator[PostgresSaver]:
    """테이블은 Alembic이 만든다(0008). setup()은 부르지 않는다(앱 계정에는 DDL 권한이 없다)."""
    with psycopg.connect(autocommit=True, row_factory=dict_row, connect_timeout=5, prepare_threshold=0) as db:
        db.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(accounts.AUTH_SCHEMA)))
        yield PostgresSaver(db)


def advance(graph, job: dict, initial: dict, *, resume_job_type: str, actions: tuple[str, ...]) -> None:
    """작업 하나만큼 그래프를 진행한다.

    검토 작업은 interrupt까지, 재개 작업은 강사 결정으로 끝까지 간다. 호출자가 작업 행을 잠그고 있어
    같은 thread_id를 두 프로세스가 동시에 진행하지 않는다.
    """
    config = {"configurable": {"thread_id": job["thread_id"]}}
    snapshot = graph.get_state(config)
    if not snapshot.values:  # 처음이거나, 그래프를 쓰기 전에 접수된 신청
        graph.invoke(initial, config, durability="sync")
    elif snapshot.next and not snapshot.interrupts:  # 노드 중간에 끊긴 실행을 잇는다
        graph.invoke(None, config, durability="sync")
    if job["job_type"] != resume_job_type:
        return
    if graph.get_state(config).interrupts:
        action = job["payload"].get("action") if isinstance(job["payload"], dict) else None
        if action not in actions:
            raise ResumeDataError("invalid_decision_action")
        graph.invoke(Command(resume={"action": action}), config, durability="sync")


def record_usage(feature: str, model: dict, reply: AuxReply, job: dict, latency_ms: int) -> None:
    """user_id를 비운다. 승인 검토에 쓴 토큰은 수강생의 일일 사용량에 넣지 않는다."""
    cost = None
    if reply.input_tokens is not None and reply.output_tokens is not None:
        cost = (
            reply.input_tokens * model["input_per_1k_usd"] + reply.output_tokens * model["output_per_1k_usd"]
        ) / 1000
    with database() as db:
        db.execute(
            """
            INSERT INTO llm_usage (
                usage_id, user_id, model_id, feature, config_version, request_id, trace_id,
                input_tokens, output_tokens, latency_ms, cost_usd, created_at
            ) VALUES (%s, NULL, %s, %s, %s, %s, %s, %s, %s, %s, %s, clock_timestamp())
            """,
            (
                f"usage-{token_hex(16)}", model["model_id"], feature, model["config_version"], job["request_id"],
                token_hex(16), reply.input_tokens, reply.output_tokens, latency_ms, cost,
            ),
        )


def feature_model(db: psycopg.Connection, feature: str) -> dict | None:
    return db.execute(
        """
        SELECT f.config_version, f.model_id, m.input_per_1k_usd, m.output_per_1k_usd
        FROM feature_models f JOIN llm_models m USING (model_id)
        WHERE f.feature = %s AND f.config_version = (SELECT max(config_version) FROM model_configs)
        """,
        (feature,),
    ).fetchone()
