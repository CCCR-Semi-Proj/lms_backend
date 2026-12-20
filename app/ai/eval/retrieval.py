"""검색 평가. 모델 없이 "정답 근거가 튜터에게 전달되는가"를 잰다.

검색기는 `Retriever` 인터페이스(app.ai.tutor.ports)면 무엇이든 넣는다. 메모리 검색기로 빠르게 설정을 비교하고,
최종 확인에는 pgvector 검색기를 같은 함수에 넣는다.

튜터는 검색 결과를 그대로 모델에 주지 않고 `select_context`로 top_k·점수·글자 수 예산에 맞게 고른다.
그래서 순위 지표(hit@k 등)와 별개로 **실제로 모델에 전달된 청크에 정답이 있는가**(context_hit)를 함께 잰다.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

from app.ai.eval.cases import EvalCase
from app.ai.eval.labeling import chunk_matches
from app.ai.tutor.models import TutorConfig
from app.ai.tutor.nodes import select_context
from app.ai.tutor.ports import Chunk, Retriever

DEFAULT_KS: tuple[int, ...] = (1, 3, 5)
DEFAULT_THRESHOLDS: tuple[float, ...] = tuple(round(i / 20, 2) for i in range(0, 20))  # 0.00 ~ 0.95


@dataclass(frozen=True)
class CaseRetrieval:
    """문제 하나의 검색 결과와 라벨 대조."""

    case: EvalCase
    ranked: tuple[Chunk, ...]  # 점수 높은 순
    hit_ranks: tuple[int, ...]  # 정답 구절을 담은 청크의 순위(1부터)
    covered: tuple[bool, ...]  # case.gold 순서대로, 어떤 청크가 담고 있는지
    scope_leak: bool  # 허용 단원 밖 청크가 섞였다(0이어야 한다)
    context_hit: bool  # 모델에 실제 전달되는 청크에 정답이 있다
    context_empty: bool  # 모델에 전달할 청크가 없다 → 튜터는 모델 호출 없이 "찾지 못했다"고 답한다
    top_score: float | None
    best_gold_score: float | None  # 정답 구절을 담은 청크 중 가장 높은 점수


def evaluate_case(case: EvalCase, retriever: Retriever, *, course_id: str, config: TutorConfig) -> CaseRetrieval:
    found = retriever.search(query=case.question, course_id=course_id, unit_ids=case.allowed_unit_ids)
    ranked = tuple(sorted(found, key=lambda c: c["score"], reverse=True))
    hit_ranks = tuple(
        rank for rank, chunk in enumerate(ranked, start=1) if any(chunk_matches(chunk, g) for g in case.gold)
    )
    covered = tuple(any(chunk_matches(chunk, g) for chunk in ranked) for g in case.gold)
    context = select_context(
        ranked, top_k=config.top_k, min_score=config.min_score, token_budget=config.context_token_budget,
    )
    gold_scores = [c["score"] for c in ranked if any(chunk_matches(c, g) for g in case.gold)]
    return CaseRetrieval(
        case=case,
        ranked=ranked,
        hit_ranks=hit_ranks,
        covered=covered,
        scope_leak=any(c["unit_id"] not in case.allowed_unit_ids for c in ranked),
        context_hit=any(chunk_matches(c, g) for c in context for g in case.gold),
        context_empty=not context,
        top_score=ranked[0]["score"] if ranked else None,
        best_gold_score=max(gold_scores) if gold_scores else None,
    )


def _rate(count: int, total: int) -> float | None:
    """분모가 0이면 None(N/A)."""
    return count / total if total else None


@dataclass(frozen=True)
class SweepPoint:
    """min_score를 이 값으로 했을 때: 답할 수 있는 문제를 살린 비율과, 답하면 안 되는 문제를 거른 비율."""

    threshold: float
    answerable_kept: float | None
    negative_rejected: float | None


@dataclass(frozen=True)
class RetrievalReport:
    n_answerable: int
    n_negative: int  # not_found + unit_locked
    ks: tuple[int, ...]
    hit_at: dict[int, float | None]  # 정답 구절을 하나라도 담은 청크가 상위 k 안에 있는 문제의 비율
    recall_at: dict[int, float | None]  # 정답 구절 중 상위 k 안에서 찾은 비율(문제별 평균이 아니라 구절 전체 기준)
    mrr: float | None  # 첫 정답 청크 순위의 역수 평균. 못 찾으면 0
    context_hit_rate: float | None  # 모델에 전달된 청크에 정답이 있는 비율
    negative_rejected: float | None  # 답하면 안 되는 문제 중 전달할 청크가 없어 모델 호출 없이 끝난 비율
    rejected_by_kind: dict[str, float | None]
    scope_leaks: int  # 허용 단원 밖 청크가 섞인 문제 수. 0이 아니면 검색기의 결함이다
    sweep: tuple[SweepPoint, ...]
    results: tuple[CaseRetrieval, ...] = field(repr=False, default=())

    def misses(self) -> list[CaseRetrieval]:
        """answerable인데 모델에 정답이 전달되지 않은 문제. 실패 분석의 출발점이다."""
        return [r for r in self.results if r.case.kind == "answerable" and not r.context_hit]

    def false_accepts(self) -> list[CaseRetrieval]:
        """답하면 안 되는데 모델에 청크가 전달된 문제."""
        return [r for r in self.results if r.case.kind != "answerable" and not r.context_empty]


def summarize(
    results: Sequence[CaseRetrieval], *, ks: Sequence[int] = DEFAULT_KS, thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> RetrievalReport:
    answerable = [r for r in results if r.case.kind == "answerable"]
    negative = [r for r in results if r.case.kind != "answerable"]

    hit_at = {k: _rate(sum(1 for r in answerable if r.hit_ranks and r.hit_ranks[0] <= k), len(answerable)) for k in ks}
    total_gold = sum(len(r.case.gold) for r in answerable)
    recall_at = {k: _rate(sum(_gold_within(r, k) for r in answerable), total_gold) for k in ks}
    mrr = _rate_sum([1 / r.hit_ranks[0] if r.hit_ranks else 0.0 for r in answerable])

    rejected_by_kind: dict[str, float | None] = {}
    for kind in ("not_found", "unit_locked"):
        group = [r for r in negative if r.case.kind == kind]
        rejected_by_kind[kind] = _rate(sum(r.context_empty for r in group), len(group))

    sweep = tuple(
        SweepPoint(
            t,
            _rate(sum(1 for r in answerable if r.best_gold_score is not None and r.best_gold_score >= t), len(answerable)),
            _rate(sum(1 for r in negative if r.top_score is None or r.top_score < t), len(negative)),
        )
        for t in thresholds
    )
    return RetrievalReport(
        n_answerable=len(answerable),
        n_negative=len(negative),
        ks=tuple(ks),
        hit_at=hit_at,
        recall_at=recall_at,
        mrr=mrr,
        context_hit_rate=_rate(sum(r.context_hit for r in answerable), len(answerable)),
        negative_rejected=_rate(sum(r.context_empty for r in negative), len(negative)),
        rejected_by_kind=rejected_by_kind,
        scope_leaks=sum(r.scope_leak for r in results),
        sweep=sweep,
        results=tuple(results),
    )


def _gold_within(result: CaseRetrieval, k: int) -> int:
    """정답 구절 중 상위 k개 청크 안에서 찾은 개수."""
    top = result.ranked[:k]
    return sum(1 for g in result.case.gold if any(chunk_matches(c, g) for c in top))


def _rate_sum(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def evaluate_retrieval(
    cases: Sequence[EvalCase],
    retriever: Retriever,
    *,
    course_id: str,
    config: TutorConfig | None = None,
    ks: Sequence[int] = DEFAULT_KS,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> RetrievalReport:
    """모든 문제를 검색기에 넣고 지표를 계산한다. config는 튜터가 실제 쓰는 값(top_k, min_score, 토큰 예산)이다."""
    config = config or TutorConfig()
    results = [evaluate_case(case, retriever, course_id=course_id, config=config) for case in cases]
    return summarize(results, ks=ks, thresholds=thresholds)
