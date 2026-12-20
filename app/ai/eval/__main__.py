"""검색 평가 실행: 청킹 전략과 최대 글자 수의 조합을 한 번에 비교한다.

    python -m app.ai.eval --cases app/ai/eval/sample/cases.jsonl --corpus app/ai/eval/sample/corpus \\
        --strategy heading fixed --max-chars 300 600 900

기본 임베딩은 단어 겹침만 보는 HashingEmbedder라서 의미 검색 성능이 아니라 **기준선**이다.
실제 임베딩은 LiteLLM으로 부른다(OpenAI는 환경 변수 또는 .env의 OPENAI_API_KEY가 필요하다):

    python -m app.ai.eval ... --embedder litellm --embedding-model text-embedding-3-small

결과는 디스크에 캐시되어 같은 청크와 질문은 다시 호출하지 않는다.
"""

import argparse
import sys

from app.ai.eval.cases import CaseFileError, load_cases, load_documents
from app.ai.eval.experiment import chunking_grid, run_experiments
from app.ai.eval.labeling import validate_cases
from app.ai.eval.report import (comparison_table, dataset_hash, failure_lines, git_revision, issue_comment,
                                sweep_table)
from app.ai.rag.embedding import Embedder, HashingEmbedder
from app.ai.tutor.models import TutorConfig

DEFAULT_CACHE = "eval_data/private/embedding-cache.sqlite"


def make_embedder(args: argparse.Namespace) -> Embedder:
    if args.embedder == "hashing":
        return HashingEmbedder()
    from dotenv import load_dotenv

    from app.ai.rag.embedding_cache import CachedEmbedder
    from app.ai.rag.litellm_embedding import LiteLLMEmbedder

    load_dotenv()  # OPENAI_API_KEY 등을 .env에서 읽는다. 키는 출력하지 않는다
    return CachedEmbedder(LiteLLMEmbedder(args.embedding_model, dimension=args.embedding_dimension), args.embedding_cache)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ai.eval", description=__doc__.split("\n")[0])
    parser.add_argument("--cases", required=True, help="문제 JSONL 파일")
    parser.add_argument("--corpus", required=True, help="머리말이 있는 .md 또는 .pdf 문서 디렉터리")
    parser.add_argument("--course", default="course-eval", help="평가용 과목 ID")
    parser.add_argument("--strategy", nargs="+", default=["fixed"], choices=["heading", "fixed"])
    parser.add_argument("--max-chars", nargs="+", type=int, default=[600])
    parser.add_argument("--overlap", nargs="+", default=["0"], help='청크 겹침. 글자 수(60) 또는 비율("10%%")')
    parser.add_argument("--top-k", nargs="+", type=int, default=[TutorConfig.top_k])
    parser.add_argument("--context-budget", nargs="+", type=int, default=[TutorConfig.context_token_budget],
                        help="모델에 넘기는 근거 본문의 총 토큰 수 상한")
    parser.add_argument("--min-score", type=float, default=TutorConfig.min_score)
    parser.add_argument("--embedder", choices=["hashing", "litellm"], default="hashing")
    parser.add_argument("--embedding-model", default="text-embedding-3-small", help="--embedder litellm일 때 모델 이름")
    parser.add_argument("--embedding-dimension", type=int, default=None, help="생략하면 모델 기본 차원")
    parser.add_argument("--embedding-cache", default=DEFAULT_CACHE, help="임베딩 캐시 파일(git에서 제외된 경로 권장)")
    parser.add_argument("--details", action="store_true", help="첫 설정의 min_score 표와 실패 문제 목록도 출력")
    parser.add_argument("--issue-comment", action="store_true",
                        help="GitHub 이슈 댓글용 마크다운만 출력(설정·지표·실패 문제 ID만, 교재 내용 없음)")
    raw_args = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_args)

    try:
        cases, documents = load_cases(args.cases), load_documents(args.corpus)
    except (CaseFileError, OSError) as exc:
        print(f"입력 오류: {exc}", file=sys.stderr)
        return 2
    problems = validate_cases(cases, documents)
    if problems:
        print("문제 파일에 오류가 있어 평가를 중단합니다:", *problems, sep="\n- ", file=sys.stderr)
        return 2

    if min(args.top_k) < 1 or min(args.context_budget) < 1:
        print("입력 오류: --top-k와 --context-budget은 1 이상이어야 합니다", file=sys.stderr)
        return 2
    tutor = TutorConfig(min_score=args.min_score)
    top_k_text = ", ".join(map(str, args.top_k))
    budget_text = ", ".join(map(str, args.context_budget))
    embedder = make_embedder(args)
    try:
        results = run_experiments(
            chunking_grid(
                args.strategy, args.max_chars, overlaps=args.overlap, budgets=args.context_budget,
                top_ks=args.top_k, tutor=tutor, embedder=embedder,
            ),
            documents, cases, course_id=args.course,
        )
    except ValueError as exc:
        print(f"입력 오류: {exc}", file=sys.stderr)
        return 2
    if args.issue_comment:
        calls = (embedder.misses, embedder.hits) if hasattr(embedder, "misses") else None
        print(issue_comment(
            results, argv=[a for a in raw_args if a != "--issue-comment"], commit=git_revision(),
            dataset=dataset_hash(args.cases, args.corpus), embedder_id=embedder.model_id, n_cases=len(cases),
            top_k=top_k_text, context_budget=budget_text, min_score=args.min_score, embed_calls=calls,
        ))
        return 1 if any(r.report.scope_leaks for r in results) else 0
    answerable = results[0].report.n_answerable
    negative = results[0].report.n_negative
    print(f"문제 {len(cases)}개 (답할 수 있는 문제 {answerable}, 답하면 안 되는 문제 {negative}), "
          f"top_k={top_k_text}, 근거 토큰 예산={budget_text}, min_score={args.min_score}, 임베딩={embedder.model_id}\n")
    print(comparison_table(results))
    if args.details:
        print("\n[min_score 조정 — 첫 설정]\n" + sweep_table(results[0].report, step=2))
        lines = failure_lines(results[0].report)
        print("\n[실패 문제 — 첫 설정]\n" + ("\n".join(lines) if lines else "없음"))
    if hasattr(embedder, "misses"):
        print(f"\n[임베딩 호출] 새로 임베딩 {embedder.misses}건, 캐시 {embedder.hits}건")
    return 1 if any(r.report.scope_leaks for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
