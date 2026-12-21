"""튜터 요청·결과·설정 타입."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from app.ai.tutor.ports import LLM, Retriever
from app.safety.harness.context import HarnessContext
from app.safety.harness.hooks import HarnessEvent, HarnessHooks

NOT_FOUND_MESSAGE = "자료에서 찾지 못했습니다."

Status = Literal["answered", "not_found", "blocked"]


@dataclass(frozen=True)
class TutorConfig:
    """튜터 동작 설정. 값은 시작값이며 평가(AI-04~06)로 조정한다.

    LIM-TOKEN-01(요청당 4000토큰)을 넘지 않게 근거 분량과 출력 상한을 작게 잡았다.
    """

    top_k: int = 6
    keyword_search: bool = False  # True면 벡터 검색에 키워드 검색을 더해 순위를 합친다(검색기가 정한 순서를 그대로 쓴다)
    min_score: float = 0.0  # 키워드 검색을 켜면: 가장 높은 벡터 점수가 이보다 낮을 때 근거 없음. 끄면: 이보다 낮은 청크를 뺀다
    context_token_budget: int = 1000  # 모델에 주는 근거 본문의 총 토큰 수 상한
    max_output_tokens: int = 500
    token_margin: float = 0.15  # 호출 전 입력 토큰 추정에 더하는 비율


@dataclass(frozen=True)
class TutorRequest:
    """run_tutor의 입력. ctx는 백엔드가 서버에서 확인한 값으로 build_context()로 만든다."""

    message: str
    ctx: HarnessContext


@dataclass(frozen=True)
class Citation:
    """검증을 통과한 근거. 발췌문은 모델이 쓴 글이 아니라 검색된 청크 원문이다."""

    chunk_id: str
    unit_id: str
    doc_id: str
    doc_version: int
    chunk_no: int
    title: str
    excerpt: str
    score: float


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    llm_calls: int
    model: str | None = None


@dataclass(frozen=True)
class BlockInfo:
    """차단 사유. rule_id가 없으면 하네스 규칙이 아닌 차단(도구 권한, 호출 순서 등)이다."""

    source: str
    reason: str
    rule_id: str | None


@dataclass(frozen=True)
class TutorResult:
    """run_tutor의 출력. 응답 JSON 변환과 저장은 백엔드가 한다.

    blocked이면 answer는 None이다. 학습자에게 보일 문구는 백엔드가 정한다.
    """

    status: Status
    answer: str | None
    citations: tuple[Citation, ...] = ()
    safe_message: str | None = None
    usage: Usage = field(default_factory=lambda: Usage(0, 0, 0))
    block: BlockInfo | None = None
    event: HarnessEvent | None = None  # 차단 이벤트 후보. 저장은 백엔드가 한다


@dataclass(frozen=True)
class TutorDeps:
    """튜터가 쓰는 외부 기능. hooks_factory는 요청마다 새 HarnessHooks를 만들어야 한다."""

    retriever: Retriever
    llm: LLM
    hooks_factory: Callable[[HarnessContext], HarnessHooks]
    config: TutorConfig = field(default_factory=TutorConfig)


class TutorModelError(RuntimeError):
    """모델 호출이 실패했다. 하네스 차단이 아니므로 호출한 쪽이 5xx 등으로 처리한다."""
