"""LiteLLM으로 보조 모델(질문 재작성, 근거 재정렬)을 부른다.

하네스와의 약속(ports.AuxLLM)은 답변 모델과 같다. 호출자가 센 prompt를 그대로 보내고, 답변 상한을 모델에 전달하고,
실제 사용량을 돌려준다. 재시도는 하지 않는다.
"""

import json
import re
from collections.abc import Callable
from typing import Any

from app.ai.litellm_gateway import model_route
from app.ai.tutor.ports import AuxReply
from app.tracing import record_tokens, span

TIMEOUT_SECONDS = 30
_JSON_START = re.compile(r"\s*(?:```(?:json)?\s*)?(?=\{)", re.I)


def unwrap_json(text: str) -> str:
    """응답 맨 앞의 JSON 객체만 돌려준다. 그런 형태가 아니면 받은 그대로 돌려준다.

    Nova와 Haiku는 response_format을 줘도 JSON을 코드 블록으로 감싸고, Haiku는 뒤에 설명도 붙인다.
    앞에 다른 글이 있거나 뒤에 객체가 또 있으면 어느 것이 판정인지 알 수 없으므로 고르지 않는다.
    """
    start = _JSON_START.match(text)
    if start is None:
        return text
    try:
        _, end = json.JSONDecoder().raw_decode(text, start.end())
    except ValueError:
        return text
    return text if "{" in text[end:] else text[start.end():end]


class LiteLLMAuxModel:
    def __init__(
        self, model: str, *, reasoning_effort: str | None = None, json_output: bool = False,
        completion_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.json_output = json_output
        self._completion_fn = completion_fn

    def complete(self, *, prompt: str, max_output_tokens: int) -> AuxReply:
        completion = self._completion_fn
        if completion is None:
            import litellm  # 불러오는 데 시간이 걸려 쓸 때 가져온다

            completion = litellm.completion
        options: dict[str, Any] = {}
        if self.json_output:
            options["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            options["reasoning_effort"] = self.reasoning_effort  # 추론 모델은 temperature를 받지 않는다
        else:
            options["temperature"] = 0
        with span("llm.completion", **{"gen_ai.request.model": self.model}) as current:
            response = completion(
                **model_route(self.model),
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=max_output_tokens,
                drop_params=True,  # 모델이 받지 않는 인자는 뺀다
                timeout=TIMEOUT_SECONDS,
                num_retries=0,
                max_retries=0,
                **options,
            )
            usage = getattr(response, "usage", None)
            record_tokens(current, usage)
        text = response.choices[0].message.content or ""
        if self.json_output:
            text = unwrap_json(text)
        return AuxReply(text, getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None), self.model)
