"""Add keyword search over document chunks (Korean-friendly character bigrams, no extra extension)."""

from alembic import op

revision = "0005_keyword_search"
down_revision = "0004_document_processing"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 한국어 형태소 분석기가 없어 글자 2개씩(2-gram) 자른 토큰과 영문·숫자 단어를 쓴다.
    # 저장(생성 컬럼)과 질의가 같은 함수를 쓰므로 토큰 규칙이 어긋나지 않는다.
    op.execute("""
        CREATE FUNCTION search_tokens(t text) RETURNS text[]
        LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$
            SELECT coalesce(
                       ARRAY(
                           SELECT substr(x.s, i, 2)
                           FROM (SELECT regexp_replace(lower(t), '[^0-9a-z가-힣]', '', 'g') AS s) x,
                                generate_series(1, greatest(length(x.s) - 1, 0)) AS i
                       ),
                       '{}'::text[]
                   )
                   || coalesce(ARRAY(SELECT m[1] FROM regexp_matches(lower(t), '[a-z0-9]+', 'g') AS m), '{}'::text[])
        $$
    """)
    # array_to_string은 STABLE이라 생성 컬럼에 바로 쓸 수 없다. 결과가 입력에만 달라지는 함수로 감싼다.
    op.execute("""
        CREATE FUNCTION search_document(t text) RETURNS tsvector
        LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$
            SELECT to_tsvector('simple'::regconfig, array_to_string(search_tokens(t), ' '))
        $$
    """)
    op.execute("""
        ALTER TABLE document_chunks
            ADD COLUMN search_vec tsvector GENERATED ALWAYS AS (search_document(body)) STORED
    """)
    op.execute("CREATE INDEX document_chunks_search_idx ON document_chunks USING gin (search_vec)")


def downgrade() -> None:
    op.execute("DROP INDEX document_chunks_search_idx")
    op.execute("ALTER TABLE document_chunks DROP COLUMN search_vec")
    op.execute("DROP FUNCTION search_document(text)")
    op.execute("DROP FUNCTION search_tokens(text)")
