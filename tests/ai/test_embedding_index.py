"""임베딩과 메모리 검색기 테스트. 튜터 그래프에 끼워 끝까지 도는지도 확인한다. DB·네트워크가 필요 없다."""

import math
from datetime import UTC, datetime

import numpy as np
import pytest

from app.ai.rag.chunking import ChunkingConfig, DocMeta, chunk_markdown
from app.ai.rag.embedding import HashingEmbedder, cosine, cosine_scores
from app.ai.rag.index import InMemoryIndex
from app.ai.tutor.fakes import FakeLLM
from app.ai.tutor.models import TutorConfig, TutorDeps, TutorRequest
from app.ai.tutor.nodes import SEARCH_TOOL_POLICY
from app.ai.tutor.service import run_tutor
from app.safety.harness.context import build_context
from app.safety.harness.hooks import DailyUsage, HarnessHooks
from app.safety.harness.output_checks import SemanticVerdict
from app.safety.harness.rules import INITIAL_RULE_VERSIONS, RuleSnapshot

S3_DOC = """\
## S3 개요

S3는 객체 스토리지 서비스다. 버킷에 객체를 저장하며 내구성이 높다.

## 스토리지 클래스

자주 접근하지 않는 데이터는 S3 Standard-IA나 Glacier 클래스에 저장해 비용을 줄인다.
"""

VPC_DOC = """\
## 보안 그룹

보안 그룹은 인스턴스 단위의 상태 저장 방화벽이다. 허용 규칙만 있다.

## 네트워크 ACL

네트워크 ACL은 서브넷 단위의 상태 비저장 방화벽이다.
"""

RDS_DOC = """\
## 다중 AZ

RDS 다중 AZ는 장애가 나면 대기 인스턴스로 자동 전환한다.
"""


def meta(doc_id, unit_id, title, version=1, course="saa"):
    return DocMeta(doc_id, version, unit_id, course, title)


def build_index(*, config=None, **kwargs):
    index = InMemoryIndex(HashingEmbedder(), **kwargs)
    for doc_id, unit, title, text in (
        ("doc-s3", "saa-u1", "S3 핵심 정리", S3_DOC),
        ("doc-vpc", "saa-u2", "VPC 보안", VPC_DOC),
        ("doc-rds", "saa-u3", "RDS 가용성", RDS_DOC),
    ):
        index.replace_document(doc_id, 1, chunk_markdown(text, meta(doc_id, unit, title), config))
    return index


# ---------- 임베딩 ----------


def test_embedding_is_deterministic_normalized_and_shaped_like_a_matrix():
    embedder = HashingEmbedder(dimension=64)
    first, second = embedder.embed(["S3 객체 스토리지", "보안 그룹"]), embedder.embed(["S3 객체 스토리지", "보안 그룹"])
    assert first.shape == (2, 64) and np.array_equal(first, second)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)


def test_embedding_no_texts_gives_an_empty_matrix():
    assert HashingEmbedder(dimension=64).embed([]).shape == (0, 64)


def test_embedding_values_are_fixed_across_processes():
    """파이썬 내장 hash()는 실행마다 달라진다. 코드에 고정된 기대값과 같아야 해시를 올바르게 쓴 것이다."""
    (vec,) = HashingEmbedder(dimension=16).embed(["s3 보안그룹"])
    assert {i: round(v, 6) for i, v in enumerate(vec) if v} == {1: 0.912871, 2: 0.182574, 15: -0.365148}


def test_related_text_is_closer_than_unrelated_text():
    embedder = HashingEmbedder()
    query, related, unrelated = embedder.embed(["S3 객체 스토리지가 뭐예요?", "S3는 객체 스토리지 서비스다.", "보안 그룹은 방화벽이다."])
    assert cosine(query, related) > cosine(query, unrelated)


def test_particle_differences_are_tolerated():
    embedder = HashingEmbedder()
    a, b, c = embedder.embed(["보안그룹", "보안그룹은", "데이터베이스"])
    assert cosine(a, b) > cosine(a, c)


def test_empty_text_gives_zero_vector_and_zero_similarity():
    (empty,), (other,) = HashingEmbedder().embed([""]), HashingEmbedder().embed(["S3"])
    assert not any(empty) and cosine(empty, other) == 0.0


def test_cosine_rejects_different_dimensions():
    with pytest.raises(ValueError):
        cosine([1.0, 0.0], [1.0])


def naive_cosine(a, b):
    """numpy 없이 정의대로 계산한 기준 구현."""
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def test_cosine_scores_match_the_plain_python_definition_on_random_vectors():
    rng = np.random.default_rng(0)
    matrix, query = rng.normal(size=(50, 32)), rng.normal(size=32)  # 정규화되지 않은 벡터도 맞아야 한다
    expected = [naive_cosine(row, query) for row in matrix]
    assert np.allclose(cosine_scores(matrix, query), expected)
    assert math.isclose(cosine(matrix[0], query), expected[0])


def test_cosine_scores_edge_cases():
    matrix = np.array([[0.0, 0.0], [3.0, 4.0], [-3.0, -4.0], [4.0, -3.0]])
    assert np.allclose(cosine_scores(matrix, np.array([3.0, 4.0])), [0.0, 1.0, -1.0, 0.0])  # 영벡터 0, 같은 방향 1, 반대 방향 -1, 직교 0
    assert not cosine_scores(matrix, np.array([0.0, 0.0])).any()  # 질문이 영벡터면 모두 0
    assert cosine_scores(np.empty((0, 2)), np.array([1.0, 0.0])).shape == (0,)


@pytest.mark.parametrize("matrix, query", [(np.ones((2, 3)), np.ones(2)), (np.ones(3), np.ones(3)), (np.ones((2, 3)), np.ones((1, 3)))])
def test_cosine_scores_reject_shape_mismatch(matrix, query):
    with pytest.raises(ValueError):
        cosine_scores(matrix, query)


# ---------- 검색 범위 (완료 기준) ----------


def test_search_returns_only_chunks_in_allowed_units():
    index = build_index()
    found = index.search(query="S3 객체 스토리지", course_id="saa", unit_ids=["saa-u2", "saa-u3"])
    assert all(c["unit_id"] in {"saa-u2", "saa-u3"} for c in found)
    assert not any(c["doc_id"] == "doc-s3" for c in found)  # 가장 관련 있는 saa-u1 문서도 범위 밖이면 제외


def test_search_with_no_allowed_unit_returns_nothing():
    assert build_index().search(query="S3 객체 스토리지", course_id="saa", unit_ids=[]) == []


def test_search_is_limited_to_the_course():
    index = build_index()
    index.replace_document("doc-k8s", 1, chunk_markdown(S3_DOC, meta("doc-k8s", "saa-u1", "다른 과목", course="kube")))
    found = index.search(query="S3 객체 스토리지", course_id="saa", unit_ids=["saa-u1"])
    assert found and all(c["doc_id"] != "doc-k8s" for c in found)


def test_results_are_sorted_by_score_with_stable_ties():
    found = build_index().search(query="방화벽 상태 저장 인스턴스", course_id="saa", unit_ids=["saa-u1", "saa-u2", "saa-u3"])
    scores = [c["score"] for c in found]
    assert scores == sorted(scores, reverse=True) and found[0]["doc_id"] == "doc-vpc"
    assert found == build_index().search(query="방화벽 상태 저장 인스턴스", course_id="saa", unit_ids=["saa-u1", "saa-u2", "saa-u3"])


def test_unrelated_query_scores_below_a_related_one():
    index = build_index()
    related = index.search(query="S3 객체 스토리지", course_id="saa", unit_ids=["saa-u1"])[0]["score"]
    unrelated = index.search(query="오늘 서울 날씨", course_id="saa", unit_ids=["saa-u1"])
    assert not unrelated or unrelated[0]["score"] < related / 2


def test_blank_query_returns_nothing():
    assert build_index().search(query="   ", course_id="saa", unit_ids=["saa-u1"]) == []


def test_limit_and_min_score_are_applied():
    assert len(build_index(limit=1).search(query="방화벽 스토리지", course_id="saa", unit_ids=["saa-u1", "saa-u2"])) == 1
    strict = build_index(min_score=0.99)
    assert strict.search(query="S3 객체 스토리지", course_id="saa", unit_ids=["saa-u1"]) == []


# ---------- 재처리 (완료 기준) ----------


def test_reprocessing_the_same_version_does_not_duplicate_chunks():
    index = build_index()
    before = len(index)
    index.replace_document("doc-s3", 1, chunk_markdown(S3_DOC, meta("doc-s3", "saa-u1", "S3 핵심 정리")))
    assert len(index) == before


def test_reprocessing_with_fewer_chunks_leaves_no_stale_chunks():
    index = InMemoryIndex(HashingEmbedder())
    small = ChunkingConfig(max_chars=60, min_chars=0)
    first = chunk_markdown(S3_DOC, meta("doc-s3", "saa-u1", "S3"), small)
    index.replace_document("doc-s3", 1, first)
    second = chunk_markdown(S3_DOC, meta("doc-s3", "saa-u1", "S3"), ChunkingConfig(max_chars=2000))
    assert len(second) < len(first)
    index.replace_document("doc-s3", 1, second)
    assert len(index) == len(second)
    ids = {c["chunk_id"] for c in index.search(query="S3 스토리지 객체", course_id="saa", unit_ids=["saa-u1"])}
    assert ids <= {f"doc-s3:1:{d.chunk_no}" for d in second}


def test_a_new_version_does_not_remove_the_old_version():
    index = build_index()
    before = len(index)
    index.replace_document("doc-s3", 2, chunk_markdown(S3_DOC, meta("doc-s3", "saa-u1", "S3 핵심 정리", version=2)))
    assert len(index) > before


def test_replacing_with_chunks_of_another_version_is_rejected():
    index = InMemoryIndex(HashingEmbedder())
    with pytest.raises(ValueError):
        index.replace_document("doc-s3", 1, chunk_markdown(S3_DOC, meta("doc-s3", "saa-u1", "S3", version=2)))


def test_search_sees_documents_added_after_an_earlier_search():
    """검색 때 만든 벡터 행렬 캐시가 문서 추가·교체 뒤에도 낡은 채로 남지 않는다."""
    index = build_index()

    def doc_ids():
        return [c["doc_id"] for c in index.search(query="쿠버네티스 파드", course_id="saa", unit_ids=["saa-u1"])]

    assert "doc-k8s" not in doc_ids()  # 이 검색으로 행렬이 만들어진다
    index.replace_document("doc-k8s", 1, chunk_markdown("## 파드\n\n쿠버네티스 파드는 배포의 최소 단위다.", meta("doc-k8s", "saa-u1", "K8s")))
    assert doc_ids()[0] == "doc-k8s"  # 새로 추가한 문서가 가장 관련 있다
    index.replace_document("doc-k8s", 1, [])
    assert "doc-k8s" not in doc_ids()  # 교체로 지운 문서는 사라진다


def test_embedder_returning_the_wrong_shape_is_rejected():
    class BadEmbedder:
        model_id, dimension = "bad", 8

        def embed(self, texts):
            return np.zeros((len(texts) + 1, 8))

    index = InMemoryIndex(BadEmbedder())
    with pytest.raises(ValueError):
        index.replace_document("doc-s3", 1, chunk_markdown(S3_DOC, meta("doc-s3", "saa-u1", "S3")))
    assert len(index) == 0  # 실패하면 아무것도 바뀌지 않는다


def test_changing_the_chunking_config_changes_what_is_indexed():
    coarse = build_index(config=ChunkingConfig(max_chars=2000))
    fine = build_index(config=ChunkingConfig(max_chars=60, min_chars=0))
    assert len(fine) > len(coarse)


# ---------- 튜터 그래프와의 통합 ----------


def _hooks_factory(ctx):
    rules = {v.rule_id: v for v in INITIAL_RULE_VERSIONS}
    return HarnessHooks(
        ctx, RuleSnapshot(rules), daily_usage=DailyUsage(1_000, 50_000), tool_policies=(SEARCH_TOOL_POLICY,),
        semantic_checker=lambda text: SemanticVerdict(True), clock=lambda: datetime(2026, 12, 18, tzinfo=UTC),
    )


def _ask(message, index, *, min_score=0.0):
    ctx = build_context(
        user_id="u-learner-1", course_id="saa", feature="tutor", requested_mode="study", request_id="req_1",
        trace_id="trace-1", completed_unit_ids={"saa-u1"}, active_exam=None, current_unit_id="saa-u2", thread_id="th-1",
    )
    deps = TutorDeps(index, FakeLLM(), _hooks_factory, TutorConfig(min_score=min_score))
    return run_tutor(TutorRequest(message, ctx), deps)


def test_tutor_answers_from_the_real_index_with_a_citation():
    result = _ask("S3는 어떤 스토리지 서비스인가요?", build_index())
    assert result.status == "answered" and result.citations
    assert all(c.unit_id in {"saa-u1", "saa-u2"} for c in result.citations)
    assert result.citations[0].doc_id == "doc-s3"


def test_tutor_cannot_cite_a_unit_the_learner_has_not_reached():
    # 질문은 saa-u3(RDS) 자료와 가장 관련 있지만 이 학습자는 saa-u3에 도달하지 않았다.
    # 범위 안의 다른 문서가 단어 일부(예: "인스턴스")로 약하게 걸릴 수는 있으나 saa-u3 문서는 절대 근거가 되지 않는다.
    result = _ask("RDS 다중 AZ 장애 전환 대기 인스턴스", build_index())
    assert all(c.doc_id != "doc-rds" and c.unit_id != "saa-u3" for c in result.citations)


def test_a_score_threshold_turns_weak_matches_into_not_found():
    result = _ask("RDS 다중 AZ 장애 전환 대기 인스턴스", build_index(), min_score=0.5)
    assert result.status == "not_found"


def test_tutor_treats_an_unrelated_question_as_not_found_with_a_score_threshold():
    result = _ask("오늘 서울 날씨 알려줘", build_index(), min_score=0.3)
    assert result.status == "not_found"
