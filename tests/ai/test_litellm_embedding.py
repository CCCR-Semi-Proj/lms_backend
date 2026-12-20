"""LiteLLM 임베딩 어댑터와 디스크 캐시 테스트. 네트워크 없이 가짜 API 함수를 끼운다."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.ai.eval import __main__ as cli
from app.ai.rag.embedding import HashingEmbedder
from app.ai.rag.embedding_cache import CachedEmbedder
from app.ai.rag.litellm_embedding import LiteLLMEmbedder

DIM = 4


def vector_for(text: str) -> list[float]:
    """텍스트마다 다르고 항상 같은 벡터."""
    seed = sum(ord(c) for c in text)
    return [float((seed + i) % 7) + 0.5 for i in range(DIM)]


class FakeAPI:
    """litellm.embedding 흉내. 호출 기록을 남기고, 응답 순서를 섞거나 실패를 낼 수 있다."""

    def __init__(self, *, fail_first=0, shuffle=False, dim=DIM, drop_last=False):
        self.calls: list[dict] = []
        self.fail_first, self.shuffle, self.dim, self.drop_last = fail_first, shuffle, dim, drop_last

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) <= self.fail_first:
            raise ConnectionError("temporary")
        batch = kwargs["input"]
        data = [SimpleNamespace(embedding=vector_for(t)[: self.dim] + [0.0] * (self.dim - DIM), index=i)
                for i, t in enumerate(batch)]
        if self.drop_last:
            data = data[:-1]
        if self.shuffle:
            data.reverse()
        return SimpleNamespace(data=data)


def embedder(api, **kw):
    return LiteLLMEmbedder("test-model", dimension=DIM, embed_fn=api, retry_wait=0, **kw)


# ---------- 어댑터 ----------


def test_embeds_in_batches_and_keeps_input_order():
    api = FakeAPI()
    texts = [f"문장 {i}" for i in range(5)]
    out = embedder(api, batch_size=2).embed(texts)
    assert [len(c["input"]) for c in api.calls] == [2, 2, 1]
    assert out.shape == (5, DIM) and np.allclose(out, [vector_for(t) for t in texts])


def test_response_order_is_restored_by_index():
    out = embedder(FakeAPI(shuffle=True)).embed(["a", "bb", "ccc"])
    assert np.allclose(out, [vector_for(t) for t in ["a", "bb", "ccc"]])


def test_requested_dimension_is_sent_to_api():
    api = FakeAPI()
    embedder(api).embed(["x"])
    assert api.calls[0]["dimensions"] == DIM and api.calls[0]["model"] == "test-model"


def test_dimension_is_probed_once_when_not_given_and_not_sent():
    api = FakeAPI()
    emb = LiteLLMEmbedder("m", embed_fn=api, retry_wait=0)
    assert emb.dimension == DIM and emb.dimension == DIM
    assert len(api.calls) == 1 and "dimensions" not in api.calls[0]
    emb.embed(["x"])
    assert "dimensions" not in api.calls[1]


def test_model_id_changes_with_dimension():
    a = LiteLLMEmbedder("m", dimension=256, embed_fn=FakeAPI())
    b = LiteLLMEmbedder("m", dimension=512, embed_fn=FakeAPI())
    assert a.model_id == "m@256" and b.model_id == "m@512"


def test_transient_error_is_retried_then_succeeds():
    api = FakeAPI(fail_first=2)
    assert embedder(api, max_attempts=3).embed(["x"]).shape == (1, DIM) and len(api.calls) == 3


def test_persistent_error_is_raised_after_max_attempts():
    api = FakeAPI(fail_first=99)
    with pytest.raises(ConnectionError):
        embedder(api, max_attempts=3).embed(["x"])
    assert len(api.calls) == 3


def test_wrong_dimension_from_api_is_rejected():
    with pytest.raises(ValueError, match="dimension"):
        embedder(FakeAPI(dim=DIM + 1)).embed(["x"])


def test_missing_embeddings_are_rejected():
    with pytest.raises(ValueError, match="asked for 2"):
        embedder(FakeAPI(drop_last=True)).embed(["a", "b"])


def test_empty_input_makes_no_call():
    api = FakeAPI()
    assert embedder(api).embed([]).shape == (0, DIM) and api.calls == []


def test_dict_style_response_items_are_accepted():
    def api(**kwargs):
        return SimpleNamespace(data=[{"embedding": vector_for(t), "index": i} for i, t in enumerate(kwargs["input"])])

    assert np.allclose(embedder(api).embed(["a"]), [vector_for("a")])


# ---------- 캐시 ----------


def cached(tmp_path, api=None):
    api = api or FakeAPI()
    return CachedEmbedder(embedder(api), tmp_path / "c.sqlite"), api


def test_second_call_is_served_from_cache_without_api(tmp_path):
    emb, api = cached(tmp_path)
    first = emb.embed(["a", "b"])
    again = emb.embed(["a", "b"])
    assert len(api.calls) == 1 and np.array_equal(first, again)  # 정확히 같다(float64로 저장)
    assert (emb.misses, emb.hits) == (2, 2)


def test_only_missing_texts_are_requested_and_order_is_kept(tmp_path):
    emb, api = cached(tmp_path)
    emb.embed(["a"])
    out = emb.embed(["b", "a", "c"])
    assert api.calls[1]["input"] == ["b", "c"]
    assert np.allclose(out, [vector_for(t) for t in ["b", "a", "c"]])


def test_duplicates_in_one_call_are_requested_once(tmp_path):
    emb, api = cached(tmp_path)
    out = emb.embed(["a", "a", "b"])
    assert api.calls[0]["input"] == ["a", "b"] and np.array_equal(out[0], out[1])


def test_cache_survives_reopening_the_file(tmp_path):
    emb, _ = cached(tmp_path)
    expected = emb.embed(["a"])
    emb.close()
    reopened, api = cached(tmp_path)
    assert np.array_equal(reopened.embed(["a"]), expected) and api.calls == []


def test_different_model_does_not_share_cache_entries(tmp_path):
    emb, _ = cached(tmp_path)
    emb.embed(["a"])
    other_api = FakeAPI()
    other = CachedEmbedder(LiteLLMEmbedder("other-model", dimension=DIM, embed_fn=other_api), tmp_path / "c.sqlite")
    other.embed(["a"])
    assert len(other_api.calls) == 1


def test_cache_rejects_inner_shape_mismatch(tmp_path):
    class Bad:
        model_id, dimension = "bad", DIM

        def embed(self, texts):
            return np.zeros((len(texts) + 1, DIM))

    with pytest.raises(ValueError, match="shape"):
        CachedEmbedder(Bad(), tmp_path / "c.sqlite").embed(["a"])


def test_cache_wraps_any_embedder_and_empty_input(tmp_path):
    emb = CachedEmbedder(HashingEmbedder(dimension=16), tmp_path / "c.sqlite")
    assert emb.embed([]).shape == (0, 16)
    assert np.allclose(emb.embed(["s3 보안그룹"]), HashingEmbedder(dimension=16).embed(["s3 보안그룹"]))


# ---------- CLI ----------


def test_cli_litellm_option_builds_cached_adapter(monkeypatch, tmp_path):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    args = cli_args("--embedder", "litellm", "--embedding-model", "m", "--embedding-dimension", "8",
                    "--embedding-cache", str(tmp_path / "c.sqlite"))
    emb = cli.make_embedder(args)
    assert isinstance(emb, CachedEmbedder) and emb.model_id == "m@8" and emb.dimension == 8


def test_cli_default_embedder_is_hashing():
    assert isinstance(cli.make_embedder(cli_args()), HashingEmbedder)


def cli_args(*extra):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", default="hashing")
    parser.add_argument("--embedding-model", default="text-embedding-3-small")
    parser.add_argument("--embedding-dimension", type=int, default=None)
    parser.add_argument("--embedding-cache", default=cli.DEFAULT_CACHE)
    return parser.parse_args(list(extra))
