from types import SimpleNamespace

import pytest

from app.ai.rag import factory
from app.ai.rag.embedding import HashingEmbedder
from app.ai.rag.litellm_embedding import LiteLLMEmbedder
from app.ai.tutor import runtime
from app.ai.tutor.models import TutorModelError
from app.backend.admin import content_worker
from app.backend.errors import ApiError


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("LMS_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("LMS_EMBEDDING_DIMENSION", raising=False)
    factory.create_embedder.cache_clear()
    yield
    factory.create_embedder.cache_clear()


def test_openai_model_and_dimension_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("LMS_EMBEDDING_MODEL", "text-embedding-3-large")
    monkeypatch.setenv("LMS_EMBEDDING_DIMENSION", "1536")
    embedder = factory.create_embedder()
    assert isinstance(embedder, LiteLLMEmbedder) and embedder.model_id == "text-embedding-3-large@1536"
    assert factory.create_embedder() is embedder  # 튜터와 작업자가 같은 설정을 쓴다


def test_hashing_is_only_used_when_asked_for(monkeypatch):
    with pytest.raises(factory.EmbeddingConfigError):
        factory.create_embedder()
    monkeypatch.setenv("LMS_EMBEDDING_MODEL", "hashing")
    assert isinstance(factory.create_embedder(), HashingEmbedder)


@pytest.mark.parametrize("dimension", ["", "0", "abc", "-1"])
def test_a_real_model_needs_a_positive_dimension(monkeypatch, dimension):
    monkeypatch.setenv("LMS_EMBEDDING_MODEL", "text-embedding-3-large")
    monkeypatch.setenv("LMS_EMBEDDING_DIMENSION", dimension)
    with pytest.raises(factory.EmbeddingConfigError):
        factory.create_embedder()


def test_timeout_is_passed_to_the_provider_call():
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(data=[{"index": 0, "embedding": [1.0, 0.0]}])

    LiteLLMEmbedder("m", dimension=2, timeout=7, embed_fn=fake).embed(["x"])
    assert seen["timeout"] == 7


def test_tutor_is_unavailable_without_embedding_settings():
    with pytest.raises(ApiError) as error:
        runtime.get_tutor_runtime()
    assert error.value.status_code == 503


def test_query_embedding_failure_becomes_a_tutor_model_error():
    class Broken(HashingEmbedder):
        def embed(self, texts):
            raise ConnectionError("secret detail")

    with pytest.raises(TutorModelError) as error:
        runtime.DocumentRetriever(None, Broken(), ()).search(query="q", course_id="c", unit_ids=["u1"])
    assert "secret" not in str(error.value)


def test_worker_does_not_start_without_settings(monkeypatch):
    monkeypatch.setattr("sys.argv", ["content_worker", "--once"])
    with pytest.raises(SystemExit) as error:
        content_worker.main()
    assert error.value.code == 2


def test_worker_marks_a_provider_failure_instead_of_crashing():
    executed = []

    class DB:
        def execute(self, query, params=()):
            executed.append(str(query))
            job = {"doc_id": "d", "version": 1, "title": "t", "unit_id": "u", "course_id": "c",
                   "file_name": "a.md", "source_text": "# 제목\n\n본문",
                   "status": "processing", "s3_version_id": None}
            return SimpleNamespace(fetchone=lambda: job)

        def transaction(self):
            from contextlib import nullcontext

            return nullcontext()

    class Broken(HashingEmbedder):
        def embed(self, texts):
            raise ConnectionError("provider down")

    assert content_worker.process_next_content(DB(), Broken()) is True
    assert "status = 'failed'" in executed[-1] and not any("DELETE FROM document_chunks" in q for q in executed)
