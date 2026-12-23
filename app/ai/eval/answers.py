"""종단 평가. 튜터(run_tutor)에 문제를 넣고 상태·근거·핵심어·토큰·지연을 잰다.

검색 평가(retrieval.py)와 달리 모델이 끼므로 모델 호출 비용이 든다. 검색 평가로 설정을 좁힌 뒤 소수의 후보만 돌린다.
자동으로 잴 수 있는 것만 잰다. 답변이 자연스러운지, 근거와 모순되지 않는지는 사람이나 LLM 판정이 필요하며
이 모듈에는 없다(AI-03 이후 판정기를 같은 결과 형식에 붙인다).
"""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from app.ai.eval.cases import EvalCase
from app.ai.eval.labeling import chunk_matches, normalize
from app.ai.tutor.models import TutorDeps, TutorModelError, TutorRequest, TutorResult
from app.ai.tutor.ports import Chunk, Retriever
from app.ai.tutor.service import run_tutor
from app.safety.harness.context import HarnessContext, build_context


class _RecordingRetriever:
    """검색기를 감싸 반환한 청크를 기록한다. 인용된 청크의 본문을 라벨과 대조하려면 필요하다."""

    def __init__(self, inner: Retriever) -> None:
        self._inner = inner
        self.seen: dict[str, Chunk] = {}

    def search(
        self, *, query: str, course_id: str, unit_ids: Sequence[str], extra_queries: Sequence[str] = (),
    ) -> list[Chunk]:
        extra = {"extra_queries": extra_queries} if extra_queries else {}
        found = self._inner.search(query=query, course_id=course_id, unit_ids=unit_ids, **extra)
        self.seen.update({c["chunk_id"]: c for c in found})
        return found


@dataclass(frozen=True)
class CaseAnswer:
    case: EvalCase
    status: str  # answered | not_found | blocked | error
    expected_status: str  # answerable이면 answered, 그 외에는 not_found
    answer: str | None
    cited_chunk_ids: tuple[str, ...]
    citation_hit: bool | None  # answerable이고 answered일 때만 값이 있다. 인용 중 정답 구절을 담은 청크가 있는가
    keywords_found: int | None  # answer_includes가 있고 answered일 때만 값이 있다
    input_tokens: int
    output_tokens: int
    llm_calls: int
    seconds: float
    error: str | None = None
    block: str | None = None  # 차단됐으면 "규칙 ID: 사유"

    @property
    def status_correct(self) -> bool:
        return self.status == self.expected_status


def _percentile(values: Sequence[float], q: float) -> float | None:
    """가장 가까운 순위 방식. 표본이 작으면 최댓값에 가까워진다."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(q * len(ordered)) - 1]


@dataclass(frozen=True)
class AnswerReport:
    n: int
    status_accuracy: float | None  # 기대한 상태(답함/찾지 못함)와 같은 비율
    false_block_rate: float | None  # answerable이 하네스에 차단된 비율(오탐)
    wrong_answer_rate: float | None  # 답하면 안 되는 문제에 답한 비율(미탐 성격)
    citation_hit_rate: float | None
    keyword_recall: float | None  # 핵심어 전체 중 답변에 들어간 비율
    mean_input_tokens: float | None
    mean_output_tokens: float | None
    mean_seconds: float | None
    p95_seconds: float | None
    errors: int
    results: tuple[CaseAnswer, ...] = field(repr=False, default=())

    def wrong(self) -> list[CaseAnswer]:
        return [r for r in self.results if not r.status_correct]


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def eval_context(case: EvalCase, *, course_id: str, user_id: str = "eval-user") -> HarnessContext:
    """문제 하나를 새 학습 모드 대화로 만든다."""
    return build_context(
        user_id=user_id, course_id=course_id, feature="tutor", requested_mode="study",
        request_id=f"eval-{case.id}", trace_id=f"eval-{case.id}", completed_unit_ids=set(case.allowed_unit_ids),
        active_exam=None, thread_id=f"eval-{case.id}",
    )


def evaluate_one(case: EvalCase, deps: TutorDeps, *, course_id: str, user_id: str = "eval-user") -> CaseAnswer:
    recorder = _RecordingRetriever(deps.retriever)
    ctx = eval_context(case, course_id=course_id, user_id=user_id)
    expected = "answered" if case.kind == "answerable" else "not_found"
    start = time.perf_counter()
    result: TutorResult | None = None
    error: str | None = None
    try:
        result = run_tutor(TutorRequest(case.question, ctx), replace(deps, retriever=recorder))
    except TutorModelError as exc:  # 모델 장애는 문제 하나의 실패로 기록하고 나머지는 계속 돌린다
        cause = exc.__cause__ or exc  # 노드가 감싼 원래 오류가 있으면 그 내용을 남긴다
        error = f"{type(cause).__name__}: {cause}"
    seconds = time.perf_counter() - start
    if result is None:
        return CaseAnswer(case, "error", expected, None, (), None, None, 0, 0, 0, seconds, error)

    cited = tuple(c.chunk_id for c in result.citations)
    citation_hit = keywords = None
    if case.kind == "answerable" and result.status == "answered":
        citation_hit = any(
            chunk_matches(recorder.seen[cid], g) for cid in cited if cid in recorder.seen for g in case.gold
        )
    if result.status == "answered" and case.answer_includes:
        text = normalize(result.answer or "").casefold()
        keywords = sum(normalize(k).casefold() in text for k in case.answer_includes)
    return CaseAnswer(
        case, result.status, expected, result.answer, cited, citation_hit, keywords,
        result.usage.input_tokens, result.usage.output_tokens, result.usage.llm_calls, seconds,
        block=f"{result.block.rule_id or result.block.source}: {result.block.reason}" if result.block else None,
    )


def evaluate_tutor(
    cases: Sequence[EvalCase], deps: TutorDeps, *, course_id: str, user_id: str = "eval-user",
) -> AnswerReport:
    """모든 문제를 새 대화로 튜터에 넣는다(문제끼리 상태를 공유하지 않는다)."""
    results = [evaluate_one(c, deps, course_id=course_id, user_id=user_id) for c in cases]
    return summarize_answers(results)


def summarize_answers(results: Sequence[CaseAnswer]) -> AnswerReport:
    answerable = [r for r in results if r.case.kind == "answerable"]
    negative = [r for r in results if r.case.kind != "answerable"]
    hits = [r.citation_hit for r in results if r.citation_hit is not None]
    kw = [r for r in results if r.keywords_found is not None]
    kw_total = sum(len(r.case.answer_includes) for r in kw)
    done = [r for r in results if r.status != "error"]
    seconds = [r.seconds for r in done]
    return AnswerReport(
        n=len(results),
        status_accuracy=_mean([float(r.status_correct) for r in results]),
        false_block_rate=_mean([float(r.status == "blocked") for r in answerable]),
        wrong_answer_rate=_mean([float(r.status == "answered") for r in negative]),
        citation_hit_rate=_mean([float(h) for h in hits]),
        keyword_recall=sum(r.keywords_found for r in kw) / kw_total if kw_total else None,
        mean_input_tokens=_mean([r.input_tokens for r in done]),
        mean_output_tokens=_mean([r.output_tokens for r in done]),
        mean_seconds=_mean(seconds),
        p95_seconds=_percentile(seconds, 0.95),
        errors=sum(r.status == "error" for r in results),
        results=tuple(results),
    )
