"""튜터가 의존하는 외부 기능의 인터페이스.

AI-01에서는 fakes.py의 가짜를 끼운다. 진짜 검색(pgvector)과 모델(LiteLLM→Bedrock)은
같은 인터페이스로 바꿔 끼운다. 그래프 코드는 바꾸지 않는다.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NotRequired, Protocol, TypedDict


class Chunk(TypedDict):
    """검색 결과 청크 하나(DOCUMENT_CHUNKS 한 행에 해당). 체크포인터에 저장되므로 단순한 값만 쓴다."""

    chunk_id: str  # "{doc_id}:{doc_version}:{chunk_no}". 모델이 인용할 때 쓰는 키
    unit_id: str
    doc_id: str
    doc_version: int
    chunk_no: int
    title: str  # 문서 버전 제목
    text: str
    score: float
    source_url: NotRequired[str]


def make_chunk_id(doc_id: str, doc_version: int, chunk_no: int) -> str:
    return f"{doc_id}:{doc_version}:{chunk_no}"


class Retriever(Protocol):
    """단원 범위 안에서 질문과 관련된 청크를 찾는다.

    unit_ids는 하네스(before_tool)가 고정한 값이다. 구현은 이 범위 밖의 청크를 돌려주면 안 된다.
    """

    def search(
        self, *, query: str, course_id: str, unit_ids: Sequence[str], extra_queries: Sequence[str] = (),
    ) -> list[Chunk]:
        """extra_queries는 같은 질문을 다르게 쓴 검색 문장(질문 재작성)이다. 구현은 query와 함께 순위에 반영한다."""
        ...


@dataclass(frozen=True)
class LLMReply:
    """모델 응답. cited_chunk_ids는 모델이 근거로 썼다고 밝힌 청크 ID이며 검증 전 값이다."""

    answer: str
    cited_chunk_ids: tuple[str, ...]
    input_tokens: int | None
    output_tokens: int | None
    model: str | None = None
    truncated: bool = False  # 출력 상한에 걸려 답을 읽을 수 없다


class LLM(Protocol):
    """근거 청크만으로 답하는 모델.

    prompt는 호출자가 조립해 토큰을 센 입력이다. 구현은 이 문자열을 바꾸거나 덧붙이지 않고 보내고,
    max_output_tokens를 모델 API의 답변 상한으로 전달해야 한다. question과 chunks는 참고용이다.
    """

    def generate(
        self, *, prompt: str, question: str, chunks: Sequence[Chunk], max_output_tokens: int,
    ) -> LLMReply: ...


@dataclass(frozen=True)
class AuxReply:
    """보조 모델(질문 재작성, 근거 재정렬)의 응답. 사용량을 모르면 None이다."""

    text: str
    input_tokens: int | None
    output_tokens: int | None
    model: str | None = None


class AuxLLM(Protocol):
    """답변이 아닌 보조 작업에 쓰는 모델. prompt는 호출자가 조립해 토큰을 센 입력이고, 구현은 바꾸지 않고 보낸다."""

    def complete(self, *, prompt: str, max_output_tokens: int) -> AuxReply: ...
