"""설정을 바꿔 가며 같은 문제를 다시 돌리는 실험 실행기.

청킹·top_k·min_score·임베딩을 한 번에 하나씩 바꿔 비교한다. 문서는 설정마다 새로 나누고 새로 색인한다.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from app.ai.eval.cases import EvalCase, EvalDocument
from app.ai.eval.retrieval import RetrievalReport, evaluate_retrieval
from app.ai.rag.chunking import ChunkingConfig, DocMeta, chunk_document
from app.ai.rag.embedding import Embedder, HashingEmbedder
from app.ai.rag.index import InMemoryIndex
from app.ai.tutor.models import TutorConfig

# 인덱스는 점수 하한 없이 후보를 넓게 받는다. 하한은 TutorConfig.min_score가 실제 튜터와 같은 곳에서 적용한다.
INDEX_FLOOR = -1.0
INDEX_LIMIT = 50


@dataclass(frozen=True)
class Experiment:
    """실험 한 가지 설정. name은 비교표의 행 이름이다."""

    name: str
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    tutor: TutorConfig = field(default_factory=TutorConfig)
    embedder: Embedder = field(default_factory=HashingEmbedder)


def build_index(
    documents: Sequence[EvalDocument], *, course_id: str, chunking: ChunkingConfig, embedder: Embedder,
) -> InMemoryIndex:
    index = InMemoryIndex(embedder, limit=INDEX_LIMIT, min_score=INDEX_FLOOR)
    for doc in documents:
        meta = DocMeta(doc.doc_id, doc.doc_version, doc.unit_id, course_id, doc.title)
        drafts = chunk_document(doc.pages or doc.text, meta, doc_format=doc.format, config=chunking)
        index.replace_document(doc.doc_id, doc.doc_version, drafts)
    return index


@dataclass(frozen=True)
class ExperimentResult:
    experiment: Experiment
    chunk_count: int
    report: RetrievalReport


def run_experiment(
    experiment: Experiment, documents: Sequence[EvalDocument], cases: Sequence[EvalCase], *, course_id: str,
) -> ExperimentResult:
    index = build_index(documents, course_id=course_id, chunking=experiment.chunking, embedder=experiment.embedder)
    report = evaluate_retrieval(cases, index, course_id=course_id, config=experiment.tutor)
    return ExperimentResult(experiment, len(index), report)


def run_experiments(
    experiments: Sequence[Experiment], documents: Sequence[EvalDocument], cases: Sequence[EvalCase], *, course_id: str,
) -> list[ExperimentResult]:
    names = [e.name for e in experiments]
    if len(names) != len(set(names)):
        raise ValueError("experiment names must be unique")
    # 청킹과 임베딩이 같으면 색인을 다시 만들지 않는다(튜터 설정만 다른 조합이 많다)
    indexes: dict[tuple[str, int], InMemoryIndex] = {}
    results = []
    for e in experiments:
        key = (e.chunking.fingerprint, id(e.embedder))
        if key not in indexes:
            indexes[key] = build_index(documents, course_id=course_id, chunking=e.chunking, embedder=e.embedder)
        report = evaluate_retrieval(cases, indexes[key], course_id=course_id, config=e.tutor)
        results.append(ExperimentResult(e, len(indexes[key]), report))
    return results


def overlap_chars(spec: str | int, max_chars: int) -> int:
    """겹침 지정값을 글자 수로 바꾼다. "10%"는 max_chars의 10%, 숫자는 글자 수다."""
    text = str(spec).strip()
    if text.endswith("%"):
        return max_chars * int(text[:-1]) // 100
    return int(text)


def chunking_grid(
    strategies: Sequence[str], max_chars: Sequence[int], *, overlaps: Sequence[str | int] = (0,),
    budgets: Sequence[int] | None = None, top_ks: Sequence[int] | None = None,
    tutor: TutorConfig | None = None, embedder: Embedder | None = None,
) -> list[Experiment]:
    """청킹 전략 × 최대 글자 수 × 겹침 × 근거 토큰 예산 × top_k의 모든 조합. 나머지 설정은 고정한다.

    이름에는 기본과 다른 항목만 붙는다. 겹침은 0이 아닌 값이 있을 때(-ov), 예산(-b)과 top_k(-k)는 여러 개일 때.
    """
    tutor = tutor or TutorConfig()
    embedder = embedder or HashingEmbedder()
    budgets = budgets or (tutor.context_token_budget,)
    top_ks = top_ks or (tutor.top_k,)
    with_overlap = any(str(o).strip() not in {"0", "0%"} for o in overlaps)
    experiments = []
    for s in strategies:
        for m in max_chars:
            for o in overlaps:
                chunking = ChunkingConfig(strategy=s, max_chars=m, overlap_chars=overlap_chars(o, m))
                for b in budgets:
                    for k in top_ks:
                        name = f"{s}-{m}"
                        name += f"-ov{chunking.overlap_chars}" if with_overlap else ""
                        name += f"-b{b}" if len(budgets) > 1 else ""
                        name += f"-k{k}" if len(top_ks) > 1 else ""
                        experiments.append(Experiment(
                            name, chunking, replace(tutor, context_token_budget=b, top_k=k), embedder,
                        ))
    return experiments
