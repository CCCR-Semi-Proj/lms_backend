"""Index unit question lists including inactive questions."""

from alembic import op

revision = "0010_unit_question_lookup"
down_revision = "0009_pre_sec_01_rule"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE INDEX questions_unit_list_idx ON questions (unit_id, is_active DESC, question_id)")


def downgrade() -> None:
    op.execute("DROP INDEX questions_unit_list_idx")
