"""환경 변수로 임베더를 만든다. 튜터 API와 문서 작업자가 같은 함수를 쓴다.

문서와 질문의 임베딩 모델이 다르면 아무것도 검색되지 않으므로, 만드는 곳을 하나로 둔다.
- LMS_EMBEDDING_MODEL: 예) text-embedding-3-large. 로컬 개발과 테스트는 hashing.
- LMS_EMBEDDING_DIMENSION: hashing이 아니면 필요하다.
- OPENAI_API_KEY: OpenAI 모델을 쓸 때. LiteLLM이 읽는다.
모델이나 차원을 바꾸면 기존 문서를 다시 처리해야 검색된다.
"""

import os
from functools import lru_cache

from app.ai.rag.embedding import Embedder, HashingEmbedder
from app.ai.rag.litellm_embedding import LiteLLMEmbedder

# 질문 한 건을 기다리는 서비스 호출이라 짧게 잡는다
TIMEOUT_SECONDS = 20
MAX_ATTEMPTS = 2


class EmbeddingConfigError(RuntimeError):
    """임베딩 설정이 없거나 잘못됐다. 조용히 다른 임베딩으로 바꾸지 않는다."""


@lru_cache(maxsize=1)
def create_embedder() -> Embedder:
    model = os.environ.get("LMS_EMBEDDING_MODEL", "").strip()
    if not model:
        raise EmbeddingConfigError("LMS_EMBEDDING_MODEL is not set")
    if model == "hashing":
        return HashingEmbedder()
    raw = os.environ.get("LMS_EMBEDDING_DIMENSION", "").strip()
    if not raw.isdigit() or int(raw) < 1:
        raise EmbeddingConfigError("LMS_EMBEDDING_DIMENSION must be a positive integer")
    return LiteLLMEmbedder(model, dimension=int(raw), timeout=TIMEOUT_SECONDS, max_attempts=MAX_ATTEMPTS)
