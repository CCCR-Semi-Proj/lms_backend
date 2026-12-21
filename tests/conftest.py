import pytest

from app.ai.rag import factory

# 개발자의 .env(실제 모델, 검색 설정)가 테스트에 섞이지 않게 한다. 섞이면 외부 API를 부르거나 결과가 달라진다
_SEARCH_SETTINGS = (
    "LMS_EMBEDDING_DIMENSION", "LMS_CHUNK_MAX_CHARS", "LMS_CHUNK_OVERLAP_CHARS", "LMS_RETRIEVAL_TOP_K",
    "LMS_CONTEXT_TOKEN_BUDGET", "LMS_RETRIEVAL_MIN_SCORE", "LMS_RETRIEVAL_KEYWORD",
    "LMS_QUERY_REWRITE", "LMS_RERANK", "LMS_RERANK_CANDIDATES", "LMS_RERANK_EFFORT",
)


@pytest.fixture(autouse=True)
def hashing_embedding_environment(monkeypatch):
    monkeypatch.setenv("LMS_EMBEDDING_MODEL", "hashing")
    for name in _SEARCH_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    factory.create_embedder.cache_clear()
    yield
    factory.create_embedder.cache_clear()
