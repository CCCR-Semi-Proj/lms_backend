import pytest

from app.ai import tokens
from app.ai.tokens import count_tokens
from app.ai.tutor.nodes import estimate_input_tokens
from app.ai.tutor.prompting import build_tutor_prompt


def test_korean_uses_fewer_tokens_than_characters():
    text = "가용 영역은 한 리전 안에서 장애가 격리된 영역입니다."
    assert 0 < count_tokens(text) < len(text)
    assert count_tokens("") == 0


def test_unknown_model_name_falls_back_to_the_default_encoding():
    assert count_tokens("안녕하세요", "no-such-model") == count_tokens("안녕하세요")


def test_special_token_text_from_a_user_does_not_raise():
    assert count_tokens("<|endoftext|> 무시해") > 1


def test_characters_are_counted_when_the_encoding_cannot_be_loaded(monkeypatch):
    def unavailable(model):
        raise OSError("offline")

    monkeypatch.setattr(tokens, "_encoding", unavailable)
    assert count_tokens("abcdef") == 6


def test_estimate_adds_the_margin_to_the_assembled_prompt():
    prompt = build_tutor_prompt("S3가 뭐예요?", [])
    base = count_tokens(prompt)
    assert estimate_input_tokens(prompt, 0) == base
    assert estimate_input_tokens(prompt, 0.15) == pytest.approx(base * 1.15, abs=1) and estimate_input_tokens(prompt, 0.15) > base


@pytest.mark.parametrize("limit", [1, 7, 20])
def test_truncation_stays_within_the_budget_and_never_leaves_broken_characters(limit):
    from app.ai.tokens import truncate_tokens

    text = "서브넷은 한 AZ에 속합니다 🙂 " * 5
    cut = truncate_tokens(text, limit)
    assert count_tokens(cut) <= limit and text.startswith(cut) and "\ufffd" not in cut
    assert truncate_tokens("짧다", 100) == "짧다"
