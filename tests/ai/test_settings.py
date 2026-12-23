from types import SimpleNamespace

import pytest

from app.ai import settings
from app.ai.rag.embedding import HashingEmbedder
from app.ai.tutor import runtime
from app.backend.admin import content_worker

NAMES = ["LMS_EMBEDDING_MODEL", "LMS_CHUNK_MAX_CHARS", "LMS_CHUNK_OVERLAP_CHARS", "LMS_RETRIEVAL_TOP_K",
         "LMS_CONTEXT_TOKEN_BUDGET", "LMS_RETRIEVAL_MIN_SCORE", "LMS_RETRIEVAL_KEYWORD",
         "LMS_QUERY_REWRITE", "LMS_RERANK", "LMS_RERANK_CANDIDATES", "LMS_RERANK_EFFORT", *settings.TOKEN_LIMITS]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)


def test_defaults_are_the_evaluated_values():
    config, chunking = settings.load_tutor_config(), settings.load_chunking()
    assert (config.top_k, config.context_token_budget, config.min_score) == (6, 1000, 0.0)
    assert (chunking.strategy, chunking.max_chars, chunking.overlap_chars) == ("fixed", 300, 60)


def test_min_score_default_follows_the_embedding_model(monkeypatch):
    monkeypatch.setenv("LMS_EMBEDDING_MODEL", "text-embedding-3-large")
    assert settings.load_tutor_config().min_score == 0.30
    monkeypatch.setenv("LMS_RETRIEVAL_MIN_SCORE", "0.2")
    assert settings.load_tutor_config().min_score == 0.2


def test_environment_overrides_the_defaults(monkeypatch):
    for name, value in [("LMS_RETRIEVAL_TOP_K", "3"), ("LMS_CONTEXT_TOKEN_BUDGET", "500"), ("LMS_CHUNK_MAX_CHARS", "100")]:
        monkeypatch.setenv(name, value)
    config = settings.load_tutor_config()
    assert (config.top_k, config.context_token_budget) == (3, 500)
    assert (settings.load_chunking().max_chars, settings.load_chunking().overlap_chars) == (100, 20)


@pytest.mark.parametrize("name, value", [
    ("LMS_RETRIEVAL_TOP_K", "0"), ("LMS_CONTEXT_TOKEN_BUDGET", "many"), ("LMS_RETRIEVAL_MIN_SCORE", "nan"),
    ("LMS_CHUNK_MAX_CHARS", "5"), ("LMS_CHUNK_OVERLAP_CHARS", "200"),
])
def test_bad_values_are_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(settings.SettingsError):
        settings.load_tutor_config()
        settings.load_chunking()


def test_retriever_limit_follows_top_k():
    seen = []

    class DB:
        def execute(self, query, params=()):
            seen.append(params)
            return SimpleNamespace(fetchone=lambda: {"nspname": "public"}, fetchall=lambda: [])

    runtime.DocumentRetriever(DB(), HashingEmbedder(), (), limit=3).search(query="q", course_id="c", unit_ids=["u1"])
    assert seen[-1][-1] == 3


@pytest.mark.parametrize("file_name, strategy", [("a.md", "heading"), ("a.pdf", "fixed"), ("a.txt", "fixed")])
def test_worker_applies_chunk_settings_only_to_non_markdown(file_name, strategy):
    rows = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def executemany(self, query, values):
            rows.extend(values)

    class DB:
        def execute(self, query, params=()):
            job = {"doc_id": "d", "version": 1, "title": "t", "unit_id": "u", "course_id": "c",
                   "file_name": file_name, "source_text": "# 제목\n\n" + "본문 " * 200,
                   "status": "processing", "s3_version_id": None}
            return SimpleNamespace(fetchone=lambda: job)

        def cursor(self):
            return Cursor()

        def transaction(self):
            from contextlib import nullcontext

            return nullcontext()

    content_worker.process_next_content(DB(), HashingEmbedder(), settings.load_chunking())
    assert {row[6].obj["strategy"] for row in rows} == {strategy}
    longest = max(len(row[3]) for row in rows)
    assert longest <= (300 if strategy == "fixed" else 600)


def test_keyword_search_is_on_by_default_and_can_be_turned_off(monkeypatch):
    assert settings.load_tutor_config().keyword_search is True
    for value in ("false", "0", "off"):
        monkeypatch.setenv("LMS_RETRIEVAL_KEYWORD", value)
        assert settings.load_tutor_config().keyword_search is False


def test_keyword_flag_rejects_other_values(monkeypatch):
    monkeypatch.setenv("LMS_RETRIEVAL_KEYWORD", "maybe")
    with pytest.raises(settings.SettingsError):
        settings.load_tutor_config()


def test_rewrite_and_rerank_defaults_and_overrides(monkeypatch):
    config = settings.load_tutor_config()
    assert (config.rewrite, config.rerank, config.rerank_candidates, config.rerank_effort) == (True, True, 20, "low")
    monkeypatch.setenv("LMS_QUERY_REWRITE", "false")
    monkeypatch.setenv("LMS_RERANK_CANDIDATES", "10")
    monkeypatch.setenv("LMS_RERANK_EFFORT", "none")
    config = settings.load_tutor_config()
    assert (config.rewrite, config.rerank_candidates, config.rerank_effort) == (False, 10, "none")


@pytest.mark.parametrize("name, value", [
    ("LMS_RERANK_EFFORT", "extreme"), ("LMS_RERANK_CANDIDATES", "3"), ("LMS_RERANK", "maybe"),
])
def test_bad_rerank_settings_are_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(settings.SettingsError):
        settings.load_tutor_config()


def test_token_limits_per_model_call_come_from_the_environment(monkeypatch):
    config = settings.load_tutor_config()
    assert [getattr(config, field) for field in settings.TOKEN_LIMITS.values()] == [6000, 2000, 1000, 1000, 300]

    for number, name in enumerate(settings.TOKEN_LIMITS, start=1):
        monkeypatch.setenv(name, str(number * 111))
    config = settings.load_tutor_config()
    assert [getattr(config, field) for field in settings.TOKEN_LIMITS.values()] == [111, 222, 333, 444, 555]

    monkeypatch.setenv("LMS_ANSWER_MAX_OUTPUT_TOKENS", "0")
    with pytest.raises(settings.SettingsError, match="LMS_ANSWER_MAX_OUTPUT_TOKENS"):
        settings.load_tutor_config()
