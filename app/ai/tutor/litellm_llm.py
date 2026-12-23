"""LiteLLM으로 채팅 모델을 부르는 튜터 LLM.

하네스와의 약속(ports.LLM): 호출자가 토큰을 센 prompt를 그대로 보내고, 답변 상한을 모델에 전달하고,
실제 사용량을 돌려준다. 재시도는 하지 않는다. 다시 부르려면 하네스의 예약을 새로 받아야 한다.
"""

import json
import logging
from collections.abc import Callable, Sequence
from typing import Any

from app.ai.litellm_gateway import model_route
from app.ai.tutor.litellm_aux import unwrap_json
from app.ai.tutor.ports import Chunk, LLMReply
from app.tracing import record_tokens, span

TIMEOUT_SECONDS = 30
_log = logging.getLogger(__name__)


class LiteLLMTutorModel:
    def __init__(self, model: str, *, completion_fn: Callable[..., Any] | None = None) -> None:
        self.model = model
        self._completion_fn = completion_fn

    def generate(self, *, prompt: str, question: str, chunks: Sequence[Chunk], max_output_tokens: int) -> LLMReply:
        completion = self._completion_fn
        if completion is None:
            import litellm  # 불러오는 데 시간이 걸려 쓸 때 가져온다

            completion = litellm.completion
        with span("llm.completion", **{"gen_ai.request.model": self.model}) as current:
            response = completion(
                **model_route(self.model),
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=max_output_tokens,
                response_format={"type": "json_object"},
                temperature=0,
                drop_params=True,  # 모델이 받지 않는 인자(추론 모델의 temperature 등)는 뺀다
                timeout=TIMEOUT_SECONDS,
                num_retries=0,
                max_retries=0,
            )
            usage = getattr(response, "usage", None)
            record_tokens(current, usage)
        choice = response.choices[0]
        answer, cited = _parse(choice.message.content)
        # 상한에 걸렸어도 JSON이 온전하면 그대로 쓴다
        truncated = not answer and getattr(choice, "finish_reason", None) == "length"
        return LLMReply(
            answer, cited, getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None), self.model,
            truncated,
        )


def _parse(content: str | None) -> tuple[str, tuple[str, ...]]:
    """{"answer": str, "cited_chunk_ids": [str]}를 읽는다.

    형식이 틀려도 예외를 내지 않는다. 이미 쓴 토큰을 기록해야 하기 때문이다. 빈 답은 not_found가 된다.
    """
    try:
        data = json.loads(unwrap_json(content or ""))
        answer, cited = data["answer"], data["cited_chunk_ids"]
        if not isinstance(answer, str) or not isinstance(cited, list):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        _log.warning("tutor model reply did not match the expected JSON shape")
        return "", ()
    return answer, tuple(item for item in cited if isinstance(item, str))
