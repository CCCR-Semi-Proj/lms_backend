"""그래프 상태. 체크포인터에 저장될 수 있으므로 단순한 값(dict, str, list)만 담는다."""

from typing import Literal, NotRequired, TypedDict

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


# search는 교재를 찾는 작업이고 나머지는 검색 없이 안내하는 이유다
TaskType = Literal["search", "greeting", "progress", "out_of_scope"]


class Task(TypedDict):
    id: str  # 요청 안에서의 번호(t1, t2)
    type: TaskType
    query: str  # search는 검색 문장, 안내 작업은 원래 질문


class TaskResult(TypedDict):
    task: Task
    # found: 근거를 찾음, no_evidence: 검색했지만 없음, notice: 검색하지 않고 안내
    status: Literal["found", "no_evidence", "notice"]
    chunks: list[Chunk]  # 학습 자료 근거. found가 아니면 비어 있다
    message: NotRequired[str]  # 조회해서 만든 안내 문구. 없으면 안내 이유의 고정 문구를 쓴다


class TutorState(TypedDict, total=False):
    message: str  # 질문 원문. 모델·검색에는 쓰지 않는다
    safe_message: str  # 하네스가 개인정보를 가린 질문. 이후 노드는 이것만 쓴다
    tasks: list[Task]  # plan이 정리한 작업. 없으면 원래 질문 하나를 검색한다
    results: list[TaskResult]  # execute가 만든 결과. 작업마다 하나이고 순서가 같다
    external: list[Chunk]  # AWS 공식 문서 근거. 재정렬하지 않고 학습 자료 뒤에 붙인다
    status: str  # answered | not_found
    answer: str
    citations: list[CitationDict]
    references: list[CitationDict]
    model: str | None
