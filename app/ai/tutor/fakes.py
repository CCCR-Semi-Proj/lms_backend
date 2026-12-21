"""테스트와 로컬 실행용 가짜 검색기·모델. 진짜 구현이 생기면 같은 인터페이스로 교체한다."""

import re
from collections.abc import Sequence

from app.ai.tokens import count_tokens
from app.ai.tutor.ports import AuxReply, Chunk, LLMReply

_TOKEN = re.compile(r"[0-9A-Za-z가-힣]+")


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN.findall(text) if len(t) >= 2}


class FakeRetriever:
    """메모리 청크에서 단어가 겹치는 것을 찾는다. 허용 단원 밖의 청크는 돌려주지 않는다."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self.calls: list[dict[str, object]] = []

    def search(
        self, *, query: str, course_id: str, unit_ids: Sequence[str], extra_queries: Sequence[str] = (),
    ) -> list[Chunk]:
        self.calls.append({
            "query": query, "course_id": course_id, "unit_ids": list(unit_ids), "extra_queries": list(extra_queries),
        })
        words = _tokens(query).union(*(_tokens(q) for q in extra_queries))
        found: list[Chunk] = []
        for chunk in self._chunks:
            if chunk["unit_id"] not in unit_ids or not words:
                continue
            hit = len(words & _tokens(chunk["text"] + " " + chunk["title"]))
            if hit:
                found.append({**chunk, "score": hit / len(words)})
        return found


class FakeLLM:
    """고정 답을 돌려준다. cite로 인용 동작을 바꿀 수 있다.

    cite: "all"(받은 청크를 전부 인용), "none"(인용 없음), "invalid"(받지 않은 청크 ID를 인용)
    """

    def __init__(
        self,
        answer: str = "자료에 따르면 그렇습니다.",
        *,
        cite: str = "all",
        usage: tuple[int | None, int | None] = (300, 120),
        error: Exception | None = None,
        model: str | None = "fake-model",
    ) -> None:
        self.answer, self.cite, self.usage, self.error, self.model = answer, cite, usage, error, model
        self.calls: list[dict[str, object]] = []

    def generate(self, *, prompt: str, question: str, chunks: Sequence[Chunk], max_output_tokens: int) -> LLMReply:
        self.calls.append({
            "prompt": prompt,
            "question": question,
            "chunk_ids": [c["chunk_id"] for c in chunks],
            "context_tokens": sum(count_tokens(c["text"]) for c in chunks),
            "max_output_tokens": max_output_tokens,
        })
        if self.error is not None:
            raise self.error
        if self.cite == "none":
            cited: tuple[str, ...] = ()
        elif self.cite == "invalid":
            cited = ("doc-not-given:1:1",)
        else:
            cited = tuple(c["chunk_id"] for c in chunks)
        return LLMReply(self.answer, cited, self.usage[0], self.usage[1], self.model)


class FakeAux:
    """보조 모델(질문 재작성, 근거 재정렬)의 가짜. 정한 문장을 그대로 돌려주고 받은 입력을 기록한다."""

    def __init__(
        self, text: str = "", *, usage: tuple[int | None, int | None] = (200, 20), error: Exception | None = None,
        model: str | None = "fake-aux",
    ) -> None:
        self.text, self.usage, self.error, self.model = text, usage, error, model
        self.calls: list[dict[str, object]] = []

    def complete(self, *, prompt: str, max_output_tokens: int) -> AuxReply:
        self.calls.append({"prompt": prompt, "max_output_tokens": max_output_tokens})
        if self.error is not None:
            raise self.error
        return AuxReply(self.text, self.usage[0], self.usage[1], self.model)
