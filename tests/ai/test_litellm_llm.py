from types import SimpleNamespace

import pytest

from app.ai.tutor.litellm_llm import LiteLLMTutorModel
from app.ai.tutor.runtime import get_tutor_runtime


def response(content, usage=(100, 20)):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=None if usage is None else SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]),
    )


def call(content, **kwargs):
    seen = {}

    def fake(**params):
        seen.update(params)
        return response(content, **kwargs)

    reply = LiteLLMTutorModel("some-model", completion_fn=fake).generate(
        prompt="PROMPT", question="q", chunks=[], max_output_tokens=500,
    )
    return reply, seen


def test_sends_the_counted_prompt_unchanged_with_the_output_limit():
    reply, seen = call('{"answer": "답", "cited_chunk_ids": ["d:1:1"]}')
    assert seen["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert seen["max_completion_tokens"] == 500 and seen["num_retries"] == 0 and seen["max_retries"] == 0
    assert (reply.answer, reply.cited_chunk_ids, reply.input_tokens, reply.output_tokens) == ("답", ("d:1:1",), 100, 20)
    assert reply.model == "some-model"


@pytest.mark.parametrize("content", [
    "그냥 글", "", None, '{"answer": "잘림', '{"answer": 1, "cited_chunk_ids": []}', '["a"]', '{"answer": "a"}',
])
def test_bad_replies_become_an_empty_answer_but_keep_usage(content):
    reply, _ = call(content)
    assert (reply.answer, reply.cited_chunk_ids) == ("", ()) and (reply.input_tokens, reply.output_tokens) == (100, 20)


def test_missing_usage_is_reported_as_unknown_not_zero():
    reply, _ = call('{"answer": "a", "cited_chunk_ids": [1, "x"]}', usage=None)
    assert (reply.input_tokens, reply.output_tokens) == (None, None) and reply.cited_chunk_ids == ("x",)


def test_service_runtime_uses_the_configured_model_name(monkeypatch):
    runtime = get_tutor_runtime()
    assert runtime.llm_for_model("model-from-db").model == "model-from-db"
    assert runtime.input_policy is None and runtime.semantic_checker is None  # 검사기가 붙기 전에는 답하지 않는다


def test_reads_json_wrapped_in_a_code_block():
    reply, _ = call('```json\n{"answer": "답", "cited_chunk_ids": ["d:1:1"]}\n```')
    assert (reply.answer, reply.cited_chunk_ids) == ("답", ("d:1:1",))


@pytest.mark.parametrize("content, finish_reason, truncated", [
    ('{"answer": "잘림', "length", True),
    ('{"answer": "a", "cited_chunk_ids": []}', "length", False),  # 상한에 걸려도 온전하면 그대로 쓴다
    ('{"answer": "잘림', "stop", False),
])
def test_only_an_unreadable_reply_at_the_output_limit_counts_as_truncated(content, finish_reason, truncated):
    reply_body = response(content)
    reply_body.choices[0].finish_reason = finish_reason
    reply = LiteLLMTutorModel("some-model", completion_fn=lambda **params: reply_body).generate(
        prompt="PROMPT", question="q", chunks=[], max_output_tokens=500,
    )
    assert reply.truncated is truncated
