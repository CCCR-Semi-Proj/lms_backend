"""Give sections independent keys and remove their document references."""

from alembic import op

revision = "0002_decouple_sections"
down_revision = "0001_lms_mvp"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE sections ADD COLUMN key text")
    op.execute("UPDATE sections SET key = section_id")
    op.execute("""
        ALTER TABLE sections
        ALTER COLUMN key SET NOT NULL,
        ADD CONSTRAINT sections_unit_id_key_unique UNIQUE (unit_id, key),
        DROP COLUMN doc_id,
        DROP COLUMN doc_version
    """)
    op.execute("COMMENT ON COLUMN sections.body IS '학습 화면에 표시할 섹션 본문(마크다운 원문)'")
    op.execute("COMMENT ON COLUMN document_chunks.source IS '출처 제목, 페이지 또는 위치 등 인용 정보'")
    op.execute("""
        UPDATE tutor_turns AS turn
        SET citations = (
            SELECT jsonb_agg(
                CASE WHEN jsonb_typeof(item) = 'object' THEN item - 'sectionId' - 'sectionTitle'
                    ELSE item END
                ORDER BY position
            )
            FROM jsonb_array_elements(turn.citations) WITH ORDINALITY AS citation(item, position)
        )
        WHERE EXISTS (
            SELECT 1 FROM jsonb_array_elements(turn.citations) AS citation(item)
            WHERE jsonb_typeof(item) = 'object' AND item ?| ARRAY['sectionId', 'sectionTitle']
        )
    """)
    op.execute("""
        COMMENT ON COLUMN tutor_turns.citations IS
        '단원 ID, 문서 ID·버전, 문서 제목, 발췌문, 유사도 점수'
    """)


def downgrade() -> None:
    raise RuntimeError("Restore a pre-upgrade backup to recover the original section-document references.")
