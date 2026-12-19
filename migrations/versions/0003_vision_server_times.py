"""Track server reception times for vision state decisions."""

from alembic import op

revision = "0003_vision_server_times"
down_revision = "0002_decouple_sections"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE vision_sessions
            ADD COLUMN state_changed_at timestamptz,
            ADD COLUMN last_inference_received_at timestamptz
    """)


def downgrade() -> None:
    op.execute("""
        ALTER TABLE vision_sessions
            DROP COLUMN state_changed_at,
            DROP COLUMN last_inference_received_at
    """)
