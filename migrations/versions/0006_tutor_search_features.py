"""Allow model settings for the tutor's query rewrite and rerank steps."""

from alembic import op

revision = "0006_tutor_search_features"
down_revision = "0005_keyword_search"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE feature_models DROP CONSTRAINT feature_models_feature_check")
    op.execute("""
        ALTER TABLE feature_models ADD CONSTRAINT feature_models_feature_check
            CHECK (feature IN ('tutor', 'tutor_rewrite', 'tutor_rerank', 'grader', 'fp_judge', 'quiz_gen'))
    """)


def downgrade() -> None:
    op.execute("DELETE FROM llm_usage WHERE feature IN ('tutor_rewrite', 'tutor_rerank')")
    op.execute("DELETE FROM feature_models WHERE feature IN ('tutor_rewrite', 'tutor_rerank')")
    op.execute("ALTER TABLE feature_models DROP CONSTRAINT feature_models_feature_check")
    op.execute("""
        ALTER TABLE feature_models ADD CONSTRAINT feature_models_feature_check
            CHECK (feature IN ('tutor', 'grader', 'fp_judge', 'quiz_gen'))
    """)
