"""튜터 요청·결과·설정 타입."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from app.ai.tutor.ports import LLM, AuxLLM, Retriever
from app.safety.harness.context import HarnessContext
from app.safety.harness.hooks import HarnessEvent, HarnessHooks

if TYPE_CHECKING:
    from app.ai.tutor.aws_documentation import AwsDocumentation

NOT_FOUND_MESSAGE = "자료에서 찾지 못했습니다."
# 검색 없이 끝내는 요청의 고정 문구
GUIDE_MESSAGES = {
    "greeting": "학습하다가 궁금한 개념을 질문하면 학습 자료에서 찾아 설명합니다.",
    "progress": "진도와 정답률, 약점 단원은 '진도 보기' 화면에서 확인할 수 있습니다.",
    "out_of_scope": "학습 자료에서 다루는 내용이 아닙니다. 지금 공부하는 과목에 관해 질문해 주세요.",
}

# 교재 질문과 섞여 답 뒤에 붙일 때 문구가 달라지는 것
MIXED_GUIDE_MESSAGES = {
    "out_of_scope": "함께 물으신 내용 중 지금 공부하는 과목과 관계없는 것은 답하지 않았습니다.",
}

Status = Literal["answered", "not_found", "blocked"]


@dataclass(frozen=True)
class TutorConfig:
    """튜터 동작 설정. 값은 시작값이며 평가(AI-04~06)로 조정한다.

    토큰 제한은 모델 호출마다 둔다(출력 상한, 근거·재정렬 입력 예산). 출력 상한은 정상 답변이 잘리지 않게 넉넉히 둔다.
    LIM-TOKEN-01(요청당 토큰 상한)을 켜 두면 호출 전에 출력 상한까지 예약하므로 긴 자료에서 차단될 수 있다(#138).
    """

    top_k: int = 6
    keyword_search: bool = False  # True면 벡터 검색에 키워드 검색을 더해 순위를 합친다(검색기가 정한 순서를 그대로 쓴다)
    min_score: float = 0.0  # 키워드 검색을 켜면: 가장 높은 벡터 점수가 이보다 낮을 때 근거 없음. 끄면: 이보다 낮은 청크를 뺀다
    plan_history_token_budget: int = 400  # plan에 넣는 최근 대화의 몫. 0이면 넣지 않는다
    answer_history_token_budget: int = 400  # 답변 모델에 주는 직전 대화의 몫. 0이면 넣지 않는다
    aws_context_token_budget: int = 500  # AWS 공식 문서 몫. 학습 자료 예산과 별개다
    context_token_budget: int = 1000  # 모델에 주는 근거 본문의 총 토큰 수 상한
    max_output_tokens: int = 2000
    guard_max_output_tokens: int = 1000  # 입력 정책, 안전성, 시험 정답 검사기
    token_margin: float = 0.15  # 호출 전 입력 토큰 추정에 더하는 비율
    rewrite: bool = False  # 발화를 작업별 검색 문장으로 정리한다(plan 단계, 모델이 설정돼 있을 때만 동작)
    rerank: bool = False  # 검색 후보를 모델이 다시 정렬해 top_k개만 전달한다(모델이 설정돼 있을 때만 동작)
    rerank_candidates: int = 20  # 재정렬에 넘기는 후보 수
    rerank_input_token_budget: int = 6000  # 재정렬에 넣는 후보 본문의 총 토큰 수. 넘으면 뒤 후보부터 뺀다
    rewrite_max_output_tokens: int = 300
    rerank_max_output_tokens: int = 1000  # 추론 모델은 추론 토큰이 포함되므로 너무 작으면 응답이 잘린다
    rerank_effort: str | None = "low"  # 추론 모델의 추론 강도. None이면 지정하지 않는다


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
    source_url: str | None = None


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
    references: tuple[Citation, ...] = ()  # 모델에 제공했지만 인용하지 않은 AWS 문서


@dataclass(frozen=True)
class PlanTurn:
    question: str  # 개인정보를 가린 값
    answer: str


@dataclass(frozen=True)
class PlanContext:
    """plan 단계가 보는 것 전부. 값은 호출하는 쪽에서 마스킹해 넘긴다."""

    question: str
    course_title: str | None = None
    unit_title: str | None = None
    history: tuple[PlanTurn, ...] = ()


@dataclass(frozen=True)
class TutorDeps:
    """튜터가 쓰는 외부 기능. hooks_factory는 요청마다 새 HarnessHooks를 만들어야 한다."""

    retriever: Retriever
    llm: LLM
    hooks_factory: Callable[[HarnessContext], HarnessHooks]
    config: TutorConfig = field(default_factory=TutorConfig)
    rewriter: AuxLLM | None = None  # plan 단계 모델. 없으면 원래 질문 하나로 검색한다
    reranker: AuxLLM | None = None  # 없으면 근거 재정렬을 건너뛴다
    aws_documentation: "AwsDocumentation | None" = None
    registered_names: tuple[str, ...] = ()
    unit_title: str | None = None  # 지금 보고 있는 단원 제목(개인정보를 가린 값)
    course_title: str | None = None
    history: tuple["PlanTurn", ...] = ()  # 같은 대화의 최근 문답(오래된 것부터, 학습 모드만)
    # 과목 ID를 받아 학습자 본인의 진도 안내 문구를 돌려준다. 없으면 progress 작업은 고정 문구로 안내한다
    progress: Callable[[str], str] | None = None


class TutorModelError(RuntimeError):
    """모델 호출이 실패했다. 하네스 차단이 아니므로 호출한 쪽이 5xx 등으로 처리한다."""
