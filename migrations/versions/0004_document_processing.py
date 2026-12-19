"""Store staged Markdown and the model used to embed document versions."""

from alembic import op

revision = "0004_document_processing"
down_revision = "0003_vision_server_times"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE document_versions
            ADD COLUMN source_text text,
            ADD COLUMN embedding_model_id text
    """)


def downgrade() -> None:
    op.execute("""
        ALTER TABLE document_versions
            DROP COLUMN source_text,
            DROP COLUMN embedding_model_id
    """)
