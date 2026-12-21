"""메모리 검색기. DB 없이 청크를 올리고 단원 범위 안에서 찾는다.

튜터의 Retriever 인터페이스(app.ai.tutor.ports)를 그대로 만족한다. 진짜 검색(pgvector)은 같은 인터페이스로 바꿔 끼운다.
평가에서 청킹 설정을 바꿔 가며 전체를 다시 색인하는 데도 쓴다. 정확 검색(전체를 훑는 방식)이라
pgvector에서 인덱스 없이 검색한 결과와 순위가 같다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.ai.rag.chunking import ChunkDraft
from app.ai.rag.embedding import Embedder, cosine_scores
from app.ai.tutor.ports import Chunk, make_chunk_id


@dataclass(frozen=True)
class _Row:
    draft: ChunkDraft
    vector: np.ndarray


class InMemoryIndex:
    """청크와 벡터를 메모리에 둔다. 같은 `(doc_id, doc_version, chunk_no)`는 덮어쓴다."""

    def __init__(self, embedder: Embedder, *, limit: int = 20, min_score: float = 0.0) -> None:
        self._embedder = embedder
        self._limit = limit
        self._min_score = min_score  # 이 점수 이하의 청크는 돌려주지 않는다
        self._rows: dict[tuple[str, int, int], _Row] = {}
        self._matrix: np.ndarray | None = None  # 검색할 때 만든 벡터 행렬. 청크가 바뀌면 지운다
        self._order: list[_Row] = []  # 행렬의 행 순서

    def __len__(self) -> int:
        return len(self._rows)

    def replace_document(self, doc_id: str, doc_version: int, drafts: Sequence[ChunkDraft]) -> int:
        """한 문서 버전의 청크를 통째로 바꾼다. 이전에 있던 같은 버전의 청크는 모두 지운다.

        upsert만 하면 청킹 설정을 바꿔 청크 수가 줄어들 때 뒤쪽 옛 청크가 남아 검색에 섞인다.
        DB에서도 같은 버전을 다시 처리할 때는 삭제 후 삽입(한 트랜잭션)이 필요하다.
        """
        for draft in drafts:
            if (draft.doc_id, draft.doc_version) != (doc_id, doc_version):
                raise ValueError("every draft must belong to the replaced document version")
        vectors = self._embedder.embed([d.text for d in drafts]) if drafts else np.empty((0, self._embedder.dimension))
        vectors = np.asarray(vectors, dtype=float)
        if vectors.shape != (len(drafts), self._embedder.dimension):
            raise ValueError(f"embedder returned shape {vectors.shape}, expected {(len(drafts), self._embedder.dimension)}")
        for key in [k for k in self._rows if k[:2] == (doc_id, doc_version)]:
            del self._rows[key]
        for draft, vector in zip(drafts, vectors, strict=True):
            self._rows[(draft.doc_id, draft.doc_version, draft.chunk_no)] = _Row(draft, vector)
        self._matrix = None
        return len(drafts)

    def search(
        self, *, query: str, course_id: str, unit_ids: Sequence[str], extra_queries: Sequence[str] = (),
    ) -> list[Chunk]:
        """과목과 단원 범위 안의 청크만 점수 순으로 돌려준다. 범위 밖 청크는 점수와 무관하게 제외한다.

        extra_queries가 있으면 청크마다 각 문장 중 가장 높은 점수를 쓴다.
        """
        if not query.strip() or not self._rows:
            return []
        if self._matrix is None:
            self._order = list(self._rows.values())
            self._matrix = np.vstack([row.vector for row in self._order])
        allowed = set(unit_ids)
        in_scope = np.array([r.draft.course_id == course_id and r.draft.unit_id in allowed for r in self._order])
        if not in_scope.any():
            return []
        query_vectors = self._embedder.embed([query, *extra_queries])
        scores = np.max([cosine_scores(self._matrix[in_scope], vector) for vector in query_vectors], axis=0)
        candidates = [row for row, ok in zip(self._order, in_scope) if ok]
        scored = [(float(s), row.draft) for s, row in zip(scores, candidates) if s > self._min_score]
        # 점수가 같으면 문서와 청크 순서로 정해 결과가 항상 같게 한다
        scored.sort(key=lambda sd: (-sd[0], sd[1].doc_id, sd[1].doc_version, sd[1].chunk_no))
        return [_to_chunk(d, s) for s, d in scored[: self._limit]]


def _to_chunk(draft: ChunkDraft, score: float) -> Chunk:
    return {
        "chunk_id": make_chunk_id(draft.doc_id, draft.doc_version, draft.chunk_no),
        "unit_id": draft.unit_id,
        "doc_id": draft.doc_id,
        "doc_version": draft.doc_version,
        "chunk_no": draft.chunk_no,
        "title": str(draft.source.get("title", draft.doc_id)),
        "text": draft.text,
        "score": score,
    }
