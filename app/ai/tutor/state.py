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


class TaskResult(TypedDict):
    query: str  # 이 작업이 묻는 것(검색 문장)
    chunks: list[Chunk]  # 학습 자료 근거. 비어 있으면 찾지 못한 작업


class TutorState(TypedDict, total=False):
    message: str  # 질문 원문. 모델·검색에는 쓰지 않는다
    safe_message: str  # 하네스가 개인정보를 가린 질문. 이후 노드는 이것만 쓴다
    tasks: list[str]  # plan이 정리한 검색 문장. 없으면 원래 질문만 검색한다
    guides: list[str]  # 검색 없이 안내할 이유(greeting, progress, out_of_scope)
    results: list[TaskResult]  # execute가 만든 작업별 결과
    external: list[Chunk]  # AWS 공식 문서 근거. 재정렬하지 않고 학습 자료 뒤에 붙인다
    status: str  # answered | not_found
    answer: str
    citations: list[CitationDict]
    references: list[CitationDict]
    model: str | None
