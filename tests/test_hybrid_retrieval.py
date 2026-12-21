"""하이브리드 검색(벡터 + 키워드)의 DB 테스트. 로컬 lms DB(pgvector)가 필요하다."""

from argparse import Namespace
from uuid import uuid4

import numpy as np
import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg import sql
from psycopg.rows import dict_row

import app.database  # noqa: F401  .env의 DB 접속 정보를 읽는다
from app.ai.tutor.runtime import DocumentRetriever

MODEL = "fake-3"


class FakeEmbedder:
    """질문 벡터를 테스트가 정한다. 청크 벡터는 DB에 직접 넣는다."""

    model_id = MODEL
    dimension = 3

    def __init__(self, query_vector, by_text=None):
        self.query_vector = query_vector
        self.by_text = by_text or {}  # 문장별로 다른 벡터를 돌려줄 때

    def embed(self, texts):
        return np.array([self.by_text.get(t, self.query_vector) for t in texts], dtype=float)


@pytest.fixture
def schema_db():
    schema = "test_hybrid_" + uuid4().hex
    config = Config("alembic.ini", cmd_opts=Namespace(x=[f"schema={schema}"]))
    config.set_main_option("path_separator", "os")
    with psycopg.connect(autocommit=True, connect_timeout=5, row_factory=dict_row) as db:
        if db.info.host not in {"localhost", "127.0.0.1", "::1"} or db.info.dbname != "lms":
            pytest.fail("테스트는 로컬 lms DB에서만 실행하세요.")
        try:
            command.upgrade(config, "head")
            db.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
            yield db, config
        finally:
            db.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def seed(db, chunks):
    """chunks: (doc_id, unit_id, version, status, 본문, 벡터)."""
    db.execute("INSERT INTO courses (course_id, title) VALUES ('saa', 'AWS')")
    db.execute("INSERT INTO courses (course_id, title) VALUES ('other', 'Other')")
    for unit, course in (("u1", "saa"), ("u2", "saa"), ("u3", "other")):
        db.execute("INSERT INTO units (unit_id, course_id, sort_order, title) VALUES (%s, %s, 1, %s)", (unit, course, unit))
    namespace = db.execute("SELECT extnamespace::regnamespace::text AS n FROM pg_extension WHERE extname = 'vector'").fetchone()["n"]
    for doc_id, unit_id, version, status, body, vector in chunks:
        db.execute("INSERT INTO documents (doc_id, unit_id, file_name) VALUES (%s, %s, 'f.pdf') ON CONFLICT DO NOTHING", (doc_id, unit_id))
        db.execute(
            "INSERT INTO document_versions (doc_id, version, title, s3_key, status, updated_at, embedding_model_id) "
            "VALUES (%s, %s, %s, 'k', %s, now(), %s) ON CONFLICT DO NOTHING", (doc_id, version, f"{doc_id} 제목", status, MODEL))
        n = db.execute("SELECT count(*) AS n FROM document_chunks WHERE doc_id = %s AND doc_version = %s", (doc_id, version)).fetchone()["n"]
        db.execute(
            sql.SQL("INSERT INTO document_chunks (doc_id, doc_version, chunk_no, body, embedding, unit_id, source) "
                    "VALUES (%s, %s, %s, %s, %s::{}.vector, %s, '{{}}'::jsonb)").format(sql.Identifier(namespace)),
            (doc_id, version, n, body, str(vector), unit_id))


def retriever(db, query_vector=(1, 0, 0), by_text=None, **kw):
    return DocumentRetriever(db, FakeEmbedder(query_vector, by_text), (), **kw)


def names(chunks):
    return [(c["doc_id"], c["chunk_no"]) for c in chunks]


def test_search_tokens_are_character_bigrams_and_ascii_words(schema_db):
    db, _ = schema_db
    tokens = db.execute("SELECT search_tokens(%s) AS t", ("NAT 게이트웨이!",)).fetchone()["t"]
    assert tokens == ["na", "at", "t게", "게이", "이트", "트웨", "웨이", "nat"]
    assert db.execute("SELECT search_tokens('') AS t").fetchone()["t"] == []
    assert db.execute("SELECT search_tokens('가') AS t").fetchone()["t"] == []


def test_search_vector_is_generated_and_indexed(schema_db):
    db, _ = schema_db
    seed(db, [("d1", "u1", 1, "completed", "라우트 테이블", [1, 0, 0])])
    row = db.execute("SELECT search_vec @@ to_tsquery('simple', '트테') AS hit FROM document_chunks").fetchone()
    assert row["hit"] is True
    index = db.execute("SELECT indexdef FROM pg_indexes WHERE indexname = 'document_chunks_search_idx'").fetchone()
    assert "gin" in index["indexdef"].lower()


def test_migration_can_be_reverted_and_reapplied(schema_db):
    db, config = schema_db
    command.downgrade(config, "0004_document_processing")
    assert db.execute("SELECT count(*) AS n FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = 'document_chunks' AND column_name = 'search_vec'").fetchone()["n"] == 0
    command.upgrade(config, "head")
    assert db.execute("SELECT count(*) AS n FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = 'document_chunks' AND column_name = 'search_vec'").fetchone()["n"] == 1


def test_keyword_match_is_added_when_the_vector_misses_it(schema_db):
    db, _ = schema_db
    seed(db, [
        ("near", "u1", 1, "completed", "전혀 다른 내용입니다", [1, 0, 0]),  # 질문 벡터와 같다
        ("kw", "u1", 1, "completed", "엔드포인트 sourceVpce 조건", [0, 1, 0]),  # 질문 벡터와 직교: 벡터 후보에서 빠진다
    ])
    vector_only = retriever(db, limit=5).search(query="sourceVpce 조건", course_id="saa", unit_ids=["u1"])
    hybrid = retriever(db, limit=5, keyword=True).search(query="sourceVpce 조건", course_id="saa", unit_ids=["u1"])
    assert names(vector_only) == [("near", 0)]
    assert set(names(hybrid)) == {("near", 0), ("kw", 0)}
    assert all(0.0 <= c["score"] <= 1.0 for c in hybrid)


def test_fusion_ranks_a_chunk_found_by_both_first(schema_db):
    db, _ = schema_db
    seed(db, [
        ("both", "u1", 1, "completed", "라우트 테이블 설명", [1, 0, 0]),
        ("vec", "u1", 1, "completed", "무관한 문장", [0.9, 0.4, 0]),
        ("kw", "u1", 1, "completed", "라우트 테이블 요약", [0, 1, 0]),
    ])
    out = retriever(db, limit=3, keyword=True).search(query="라우트 테이블", course_id="saa", unit_ids=["u1"])
    assert names(out)[0] == ("both", 0)
    assert len(out) == 3


def test_min_score_applies_to_the_best_vector_score_of_the_question(schema_db):
    db, _ = schema_db
    seed(db, [("a", "u1", 1, "completed", "서브넷 설명", [1, 0, 0]), ("b", "u1", 1, "completed", "서브넷 요약", [0, 1, 0])])
    ok = retriever(db, limit=5, keyword=True, min_score=0.5).search(query="서브넷", course_id="saa", unit_ids=["u1"])
    assert names(ok) == [("a", 0), ("b", 0)]  # b는 벡터 점수가 낮아도 키워드로 찾았으므로 남는다
    unrelated = retriever(db, (0, 0, 1), limit=5, keyword=True, min_score=0.5).search(query="서브넷", course_id="saa", unit_ids=["u1"])
    assert unrelated == []  # 키워드는 맞아도 최고 벡터 점수가 기준 미만이면 근거 없음
    no_gate = retriever(db, (0, 0, 1), limit=5, keyword=True).search(query="서브넷", course_id="saa", unit_ids=["u1"])
    assert len(no_gate) == 2


def test_only_the_latest_completed_version_in_scope_is_searched(schema_db):
    db, _ = schema_db
    seed(db, [
        ("d", "u1", 1, "completed", "서브넷 옛 버전", [1, 0, 0]),
        ("d", "u1", 2, "completed", "서브넷 새 버전", [1, 0, 0]),
        ("d", "u1", 3, "processing", "서브넷 처리 중", [1, 0, 0]),
        ("outside", "u2", 1, "completed", "서브넷 허용 단원 밖", [1, 0, 0]),
        ("foreign", "u3", 1, "completed", "서브넷 다른 과목", [1, 0, 0]),
    ])
    out = retriever(db, limit=10, keyword=True).search(query="서브넷", course_id="saa", unit_ids=["u1"])
    assert [(c["doc_id"], c["doc_version"]) for c in out] == [("d", 2)]


def test_keyword_off_keeps_the_vector_only_behaviour(schema_db):
    db, _ = schema_db
    seed(db, [("a", "u1", 1, "completed", "서브넷", [1, 0, 0]), ("b", "u1", 1, "completed", "서브넷 키워드", [0, 1, 0])])
    out = retriever(db, limit=5).search(query="서브넷", course_id="saa", unit_ids=["u1"])
    assert names(out) == [("a", 0)]


def test_empty_keyword_query_falls_back_to_the_vector_ranking(schema_db):
    db, _ = schema_db
    seed(db, [("a", "u1", 1, "completed", "서브넷", [1, 0, 0])])
    out = retriever(db, limit=5, keyword=True).search(query="?!", course_id="saa", unit_ids=["u1"])
    assert names(out) == [("a", 0)]


def test_extra_query_adds_its_vector_and_keyword_rankings(schema_db):
    db, _ = schema_db
    seed(db, [
        ("plain", "u1", 1, "completed", "다른 내용", [1, 0, 0]),
        ("target", "u1", 1, "completed", "라우트 테이블이 경로를 정한다", [0, 1, 0]),
    ])
    r = retriever(db, (1, 0, 0), {"경로 결정": [0, 1, 0]}, limit=5, keyword=True)
    without = r.search(query="길 찾기", course_id="saa", unit_ids=["u1"])
    with_extra = r.search(query="길 찾기", course_id="saa", unit_ids=["u1"], extra_queries=["경로 결정"])
    assert names(without) == [("plain", 0)]
    assert set(names(with_extra)) == {("plain", 0), ("target", 0)}
    target = next(c for c in with_extra if c["doc_id"] == "target")
    assert target["score"] == pytest.approx(1.0)  # 청크 점수는 두 문장 중 높은 쪽


def test_min_score_gate_uses_the_best_vector_score_over_all_queries(schema_db):
    db, _ = schema_db
    seed(db, [("a", "u1", 1, "completed", "서브넷 설명", [0, 1, 0])])
    r = retriever(db, (1, 0, 0), {"서브넷": [0, 1, 0]}, limit=5, keyword=True, min_score=0.5)
    assert r.search(query="무관한 말", course_id="saa", unit_ids=["u1"]) == []
    assert names(r.search(query="무관한 말", course_id="saa", unit_ids=["u1"], extra_queries=["서브넷"])) == [("a", 0)]


def test_extra_query_is_ignored_without_keyword_search(schema_db):
    db, _ = schema_db
    seed(db, [("a", "u1", 1, "completed", "서브넷", [1, 0, 0]), ("b", "u1", 1, "completed", "다른 것", [0, 1, 0])])
    out = retriever(db, (1, 0, 0), {"x": [0, 1, 0]}, limit=5).search(
        query="서브넷", course_id="saa", unit_ids=["u1"], extra_queries=["x"],
    )
    assert names(out) == [("a", 0)]


def test_feature_migration_allows_rewrite_and_rerank_and_reverts(schema_db):
    db, config = schema_db
    db.execute("INSERT INTO model_configs VALUES (1, 100, 1)")
    db.execute("INSERT INTO llm_models VALUES ('m', 'p', 0, 0)")
    for feature in ("tutor", "tutor_rewrite", "tutor_rerank"):
        db.execute("INSERT INTO feature_models VALUES (1, %s, 'm')", (feature,))
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute("INSERT INTO feature_models VALUES (1, 'unknown', 'm')")
    command.downgrade(config, "0005_keyword_search")
    assert [r["feature"] for r in db.execute("SELECT feature FROM feature_models").fetchall()] == ["tutor"]
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute("INSERT INTO feature_models VALUES (1, 'tutor_rerank', 'm')")
    command.upgrade(config, "head")
