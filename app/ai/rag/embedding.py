"""임베딩 인터페이스와 테스트용 구현, 유사도 계산.

문서와 질문은 같은 임베딩 모델과 차원을 써야 한다. 진짜 구현(Bedrock 임베딩 API)은 같은 인터페이스로 추가한다.
임베딩은 `(텍스트 개수, 차원)` 모양의 numpy 배열로 주고받는다.
"""

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """텍스트를 같은 길이의 벡터로 바꾼다."""

    model_id: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """`(len(texts), dimension)` 모양의 실수 배열을 돌려준다."""
        ...


_TOKEN = re.compile(r"[0-9A-Za-z가-힣]+")


class HashingEmbedder:
    """단어와 글자 2-gram을 해시로 벡터에 모으는 결정적 임베딩.

    의미를 이해하는 임베딩이 아니라 **표면 단어가 겹치는 정도**를 잰다. 모델·네트워크 없이 같은 입력에 항상 같은
    벡터를 돌려주므로 테스트와 키워드 수준의 기준선 측정에 쓴다. 글자 2-gram 덕분에 "보안그룹"과 "보안그룹은"
    같은 조사 차이에는 어느 정도 견딘다. 벡터는 길이 1로 정규화한다(영벡터 제외).
    """

    def __init__(self, dimension: int = 256, model_id: str = "hashing-v1") -> None:
        if type(dimension) is not int or dimension < 8:
            raise ValueError("dimension must be an integer >= 8")
        self.dimension = dimension
        self.model_id = model_id

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension))
        for row, text in enumerate(texts):
            for token in _TOKEN.findall(text.lower()):
                self._add(matrix[row], token, 1.0)
                for i in range(len(token) - 1):
                    self._add(matrix[row], token[i : i + 2], 0.5)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)

    def _add(self, vector: np.ndarray, feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()  # hash()는 실행마다 달라 쓰지 않는다
        index = int.from_bytes(digest[:4], "big") % self.dimension
        vector[index] += weight if digest[4] & 1 else -weight


def cosine_scores(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """행렬의 각 행과 질문 벡터의 코사인 유사도. 길이가 0인 벡터와의 유사도는 0이다.

    matrix는 `(개수, 차원)`, query는 `(차원,)`. 차원이 다르면 ValueError.
    """
    matrix = np.asarray(matrix, dtype=float)
    query = np.asarray(query, dtype=float)
    if matrix.ndim != 2 or query.ndim != 1 or matrix.shape[1] != query.shape[0]:
        raise ValueError(f"shape mismatch: matrix {matrix.shape}, query {query.shape}")
    row_norms = np.linalg.norm(matrix, axis=1)
    query_norm = np.linalg.norm(query)
    dots = matrix @ query
    denominator = row_norms * query_norm
    return np.divide(dots, denominator, out=np.zeros_like(dots), where=denominator > 0)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """벡터 두 개의 코사인 유사도. 길이가 다르면 ValueError, 영벡터가 있으면 0.0."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("vectors must be one-dimensional and have the same dimension")
    return float(cosine_scores(a[None, :], b)[0])
