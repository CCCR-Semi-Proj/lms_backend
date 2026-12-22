"""그래프 상태. 체크포인터에 저장될 수 있으므로 단순한 값(dict, str, list)만 담는다."""

from typing import NotRequired, TypedDict

from app.ai.tutor.ports import Chunk


class CitationDict(TypedDict):
    chunk_id: str
    unit_id: str
    doc_id: str
    doc_version: int
    chunk_no: int
    title: str
    excerpt: str
    score: float
    source_url: NotRequired[str]


class TutorState(TypedDict, total=False):
    message: str  # 질문 원문. 모델·검색에는 쓰지 않는다
    safe_message: str  # 하네스가 개인정보를 가린 질문. 이후 노드는 이것만 쓴다
    search_query: str  # 질문을 검색용 문장으로 바꾼 것. 없으면 원래 질문만 검색한다
    chunks: list[Chunk]  # 모델에 줄 근거 후보
    status: str  # answered | not_found
    answer: str
    citations: list[CitationDict]
    model: str | None
