"""Tables for the LangGraph PostgreSQL checkpointer (langgraph-checkpoint-postgres 3.x)."""

from alembic import op

revision = "0008_langgraph_checkpoints"
down_revision = "0007_s3_content_storage"
branch_labels = None
depends_on = None

# PostgresSaver.setup()을 실행하지 않는다. 앱 계정에는 DDL 권한이 없고, setup()의 CREATE INDEX CONCURRENTLY는
# 트랜잭션 안에서 돌 수 없다. 아래는 PostgresSaver.MIGRATIONS를 모두 적용한 결과이며, 적용한 번호도 기록해
# 누가 setup()을 불러도 다시 실행하지 않게 한다.
STATEMENTS = [
    "CREATE TABLE checkpoint_migrations (v integer PRIMARY KEY)",
    """
    CREATE TABLE checkpoints (
        thread_id text NOT NULL,
        checkpoint_ns text NOT NULL DEFAULT '',
        checkpoint_id text NOT NULL,
        parent_checkpoint_id text,
        type text,
        checkpoint jsonb NOT NULL,
        metadata jsonb NOT NULL DEFAULT '{}',
        PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
    )
    """,
    """
    CREATE TABLE checkpoint_blobs (
        thread_id text NOT NULL,
        checkpoint_ns text NOT NULL DEFAULT '',
        channel text NOT NULL,
        version text NOT NULL,
        type text NOT NULL,
        blob bytea,
        PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
    )
    """,
    """
    CREATE TABLE checkpoint_writes (
        thread_id text NOT NULL,
        checkpoint_ns text NOT NULL DEFAULT '',
        checkpoint_id text NOT NULL,
        task_id text NOT NULL,
        idx integer NOT NULL,
        channel text NOT NULL,
        type text,
        blob bytea NOT NULL,
        task_path text NOT NULL DEFAULT '',
        PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
    )
    """,
    "CREATE INDEX checkpoints_thread_id_idx ON checkpoints (thread_id)",
    "CREATE INDEX checkpoint_blobs_thread_id_idx ON checkpoint_blobs (thread_id)",
    "CREATE INDEX checkpoint_writes_thread_id_idx ON checkpoint_writes (thread_id)",
    "INSERT INTO checkpoint_migrations (v) SELECT generate_series(0, 9)",
]


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    op.execute("DROP TABLE checkpoint_writes, checkpoint_blobs, checkpoints, checkpoint_migrations")
