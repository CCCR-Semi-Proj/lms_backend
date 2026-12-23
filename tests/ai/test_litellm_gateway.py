"""채팅 호출이 LiteLLM 프록시를 거치는지. 실제 모델·네트워크를 쓰지 않는다."""

from types import SimpleNamespace

import pytest

from app.ai.litellm_gateway import model_route
from app.ai.tutor.litellm_aux import LiteLLMAuxModel
from app.ai.tutor.litellm_llm import LiteLLMTutorModel


def test_models_are_called_directly_without_a_proxy_url(monkeypatch):
    monkeypatch.setenv("LMS_LITELLM_URL", "  ")

    assert model_route("gpt-x") == {"model": "gpt-x"}


@pytest.mark.parametrize("key, sent", [("secret", "secret"), ("", "no-key")])
def test_both_adapters_go_through_the_proxy_and_keep_the_model_id(monkeypatch, key, sent):
    monkeypatch.setenv("LMS_LITELLM_URL", "http://litellm.lms:4000")
    monkeypatch.setenv("LMS_LITELLM_API_KEY", key)
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content='{"answer": "a", "cited_chunk_ids": []}')
        usage = SimpleNamespace(prompt_tokens=7, completion_tokens=3)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    answer = LiteLLMTutorModel("bedrock/m", completion_fn=completion).generate(
        prompt="p", question="q", chunks=[], max_output_tokens=10,
    )
    aux = LiteLLMAuxModel("bedrock/m", completion_fn=completion).complete(prompt="p", max_output_tokens=10)

    assert [c["model"] for c in calls] == ["litellm_proxy/bedrock/m"] * 2
    assert all(c["api_base"] == "http://litellm.lms:4000" and c["api_key"] == sent for c in calls)
    assert all(c["extra_body"] == {"drop_params": True} for c in calls)
    assert answer.model == aux.model == "bedrock/m"  # 사용량·비용 기록은 DB의 모델 ID를 쓴다
