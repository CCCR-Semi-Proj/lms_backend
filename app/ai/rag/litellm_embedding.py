"""LiteLLM으로 임베딩 API를 부르는 Embedder.

모델 이름만 바꿔 공급자를 바꾼다("text-embedding-3-small" → OpenAI, "bedrock/amazon.titan-embed-text-v2:0" → Bedrock 등).
공급자별 인증은 LiteLLM이 환경 변수에서 읽는다(OpenAI는 OPENAI_API_KEY). 키를 코드나 저장소에 넣지 않는다.

litellm은 불러오는 데 시간이 걸려 실제로 부를 때만 가져온다.
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from app.tracing import span

_PROBE_TEXT = "dimension probe"


class LiteLLMEmbedder:
    """텍스트 묶음을 batch_size씩 나눠 임베딩한다. 일시적 오류는 max_attempts번까지 다시 시도한다.

    dimension을 주면 그 값을 API에도 `dimensions`로 보낸다(OpenAI text-embedding-3 계열은 차원을 줄일 수 있다).
    주지 않으면 모델의 기본 차원을 처음 쓸 때 한 번 호출해 알아낸다.
    """

    def __init__(
        self,
        model: str,
        *,
        dimension: int | None = None,
        batch_size: int = 64,
        max_attempts: int = 3,
        retry_wait: float = 1.0,
        timeout: float | None = None,
        embed_fn: Callable[..., Any] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.model = model
        self._requested_dimension = dimension
        self._dimension = dimension
        self._batch_size = batch_size
        self._timeout = timeout
        self._embed_fn = embed_fn
        self._call = retry(
            stop=stop_after_attempt(max_attempts), wait=wait_fixed(retry_wait),
            retry=retry_if_exception_type(Exception), reraise=True,
        )(self._request)

    @property
    def model_id(self) -> str:
        return f"{self.model}@{self.dimension}"

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._dimension = self._request([_PROBE_TEXT]).shape[1]
        return self._dimension

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension))
        parts = [self._call(list(texts[i:i + self._batch_size])) for i in range(0, len(texts), self._batch_size)]
        vectors = np.vstack(parts)
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"{self.model} returned dimension {vectors.shape[1]}, expected {self.dimension}")
        return vectors

    def _request(self, batch: list[str]) -> np.ndarray:
        embed_fn = self._embed_fn
        if embed_fn is None:
            import litellm  # 불러오는 데 시간이 걸려 쓸 때 가져온다

            embed_fn = litellm.embedding
        kwargs: dict[str, Any] = {"model": self.model, "input": batch}
        if self._requested_dimension is not None:
            kwargs["dimensions"] = self._requested_dimension
        if self._timeout is not None:
            kwargs["timeout"] = self._timeout
        with span("llm.embedding", **{"gen_ai.request.model": self.model, "batch_size": len(batch)}):
            response = embed_fn(**kwargs)
        items = sorted(response.data, key=lambda item: _field(item, "index"))
        if len(items) != len(batch):
            raise ValueError(f"asked for {len(batch)} embeddings, got {len(items)}")
        return np.asarray([_field(item, "embedding") for item in items], dtype=float)


def _field(item: Any, name: str) -> Any:
    """응답 항목은 객체이거나 dict다."""
    return item[name] if isinstance(item, dict) else getattr(item, name)
