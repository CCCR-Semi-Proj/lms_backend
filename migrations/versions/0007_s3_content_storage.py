"""Store the S3 object version for newly uploaded Markdown."""

from alembic import op

revision = "0007_s3_content_storage"
down_revision = "0006_tutor_search_features"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE document_versions
            ADD COLUMN s3_bucket text,
            ADD COLUMN s3_version_id text,
            DROP CONSTRAINT document_versions_status_check,
            ADD CONSTRAINT document_versions_status_check
                CHECK (status IN ('uploaded', 'pending', 'processing', 'completed', 'failed')),
            ADD CONSTRAINT document_versions_s3_source_check CHECK (
                (s3_bucket IS NULL AND s3_version_id IS NULL AND status <> 'pending')
                OR (s3_bucket IS NOT NULL AND s3_bucket <> '' AND s3_version_id IS NOT NULL
                    AND s3_version_id NOT IN ('', 'null') AND source_text IS NULL)
            )
    """)


def downgrade() -> None:
    op.execute("""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM document_versions WHERE s3_version_id IS NOT NULL) THEN
                RAISE EXCEPTION 'Restore S3-backed source text before downgrading document storage';
            END IF;
        END;
        $$
    """)
    op.execute("""
        ALTER TABLE document_versions
            DROP CONSTRAINT document_versions_s3_source_check,
            DROP CONSTRAINT document_versions_status_check,
            ADD CONSTRAINT document_versions_status_check
                CHECK (status IN ('uploaded', 'processing', 'completed', 'failed')),
            DROP COLUMN s3_version_id,
            DROP COLUMN s3_bucket
    """)
