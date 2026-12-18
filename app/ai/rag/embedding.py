"""임베딩 인터페이스와 테스트용 구현.

문서와 질문은 같은 임베딩 모델과 차원을 써야 한다. 진짜 구현(Bedrock 임베딩 API)은 같은 인터페이스로 추가한다.
"""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    """텍스트를 같은 길이의 벡터로 바꾼다."""

    model_id: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


_TOKEN = re.compile(r"[0-9A-Za-z가-힣]+")


class HashingEmbedder:
    """단어와 글자 2-gram을 해시로 벡터에 모으는 결정적 임베딩.

    의미를 이해하는 임베딩이 아니라 **표면 단어가 겹치는 정도**를 잰다. 모델·네트워크 없이 같은 입력에 항상 같은
    벡터를 돌려주므로 테스트와 키워드 수준의 기준선 측정에 쓴다. 글자 2-gram 덕분에 "보안그룹"과 "보안그룹은"
    같은 조사 차이에는 어느 정도 견딘다.
    """

    def __init__(self, dimension: int = 256, model_id: str = "hashing-v1") -> None:
        if type(dimension) is not int or dimension < 8:
            raise ValueError("dimension must be an integer >= 8")
        self.dimension = dimension
        self.model_id = model_id

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in _TOKEN.findall(text.lower()):
            self._add(vector, token, 1.0)
            for i in range(len(token) - 1):
                self._add(vector, token[i : i + 2], 0.5)
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector

    def _add(self, vector: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()  # hash()는 실행마다 달라 쓰지 않는다
        index = int.from_bytes(digest[:4], "big") % self.dimension
        vector[index] += weight if digest[4] & 1 else -weight


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """코사인 유사도. 길이가 다르면 ValueError, 영벡터가 있으면 0.0."""
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
