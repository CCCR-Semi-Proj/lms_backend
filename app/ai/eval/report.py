"""평가 결과를 마크다운 표로 만든다. README·PR·발표 자료에 그대로 붙인다."""

import hashlib
import shlex
import subprocess
import unicodedata
from collections.abc import Sequence
from pathlib import Path

from app.ai.eval.experiment import ExperimentResult
from app.ai.eval.retrieval import RetrievalReport


def pct(value: float | None) -> str:
    """비율을 퍼센트로. 분모가 0이라 계산할 수 없으면 N/A."""
    return "N/A" if value is None else f"{value * 100:.1f}%"


def comparison_table(results: Sequence[ExperimentResult]) -> str:
    """설정별 한 줄 비교표."""
    ks = results[0].report.ks if results else ()
    head = ["설정", "청크 수", *[f"hit@{k}" for k in ks], "MRR", "전달 적중", "부정 거름", "범위 위반"]
    rows = [head, ["---"] * len(head)]
    for r in results:
        rep = r.report
        mrr = "N/A" if rep.mrr is None else f"{rep.mrr:.3f}"
        rows.append([
            r.experiment.name, str(r.chunk_count), *[pct(rep.hit_at[k]) for k in ks],
            mrr, pct(rep.context_hit_rate), pct(rep.negative_rejected), str(rep.scope_leaks),
        ])
    return _table(rows)


def sweep_table(report: RetrievalReport, *, step: int = 1) -> str:
    """min_score를 올릴 때 답할 문제를 얼마나 잃고 막을 문제를 얼마나 거르는지."""
    rows = [["min_score", "답할 문제 유지", "막을 문제 거름"], ["---"] * 3]
    for point in report.sweep[::step]:
        rows.append([f"{point.threshold:.2f}", pct(point.answerable_kept), pct(point.negative_rejected)])
    return _table(rows)


def failure_lines(report: RetrievalReport) -> list[str]:
    """실패한 문제 목록. 평균 점수보다 개별 실패를 읽는 것이 개선에 더 도움이 된다."""
    lines = []
    for r in report.misses():
        found = ", ".join(f"{c['chunk_id']}({c['score']:.2f})" for c in r.ranked[:3]) or "검색 결과 없음"
        lines.append(f"- [{r.case.id}] 정답이 전달되지 않음: {r.case.question} → 상위 {found}")
    for r in report.false_accepts():
        lines.append(f"- [{r.case.id}] {r.case.kind}인데 청크가 전달됨(최고 {r.top_score:.2f}): {r.case.question}")
    for r in report.results:
        if r.scope_leak:
            lines.append(f"- [{r.case.id}] 범위 위반: 허용 단원 밖 청크가 검색됨")
    return lines


def _table(rows: Sequence[Sequence[str]]) -> str:
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def failure_ids(report: RetrievalReport) -> list[str]:
    """실패한 문제의 ID만. 질문과 청크 본문은 넣지 않는다(공개 이슈에 붙이는 용도)."""
    ids = [r.case.id for r in report.misses()] + [r.case.id for r in report.false_accepts()]
    ids += [r.case.id for r in report.results if r.scope_leak]
    return sorted(set(ids))


def dataset_hash(cases_path: str | Path, corpus_dir: str | Path) -> str:
    """질문 파일과 문서 파일이 같은지 확인하는 짧은 해시. 질문이나 문서를 고치면 값이 바뀐다."""
    digest = hashlib.sha256()
    digest.update(Path(cases_path).read_bytes())
    for path in sorted(Path(corpus_dir).iterdir(), key=lambda p: unicodedata.normalize("NFC", p.name)):
        if path.is_file() and path.suffix in {".md", ".pdf"}:
            digest.update(unicodedata.normalize("NFC", path.name).encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()[:8]


def git_revision() -> str:
    """실행 시점의 코드 커밋. 코드(app, 의존성)에 커밋되지 않은 변경이나 새 파일이 있으면 표시한다. git이 없으면 N/A."""
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", ":/app", ":/pyproject.toml", ":/uv.lock"], capture_output=True, text=True,
                               check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "N/A"
    return f"{rev} (커밋되지 않은 변경 있음)" if dirty else rev


def issue_comment(
    results: Sequence[ExperimentResult], *, argv: Sequence[str], commit: str, dataset: str, embedder_id: str,
    n_cases: int, top_k: int | str, context_budget: int | str, min_score: float, embed_calls: tuple[int, int] | None = None,
) -> str:
    """GitHub 이슈 댓글로 붙일 마크다운. 설정, 지표, 실패 문제 ID만 담고 교재 내용은 담지 않는다."""
    first = results[0].report
    lines = [
        "### 실행 조건",
        f"- 명령: `{shlex.join(['python', '-m', 'app.ai.eval', *argv])}`",
        f"- 코드 커밋: {commit}",
        f"- 데이터 해시: `{dataset}` (질문 {n_cases}개: 답할 수 있는 {first.n_answerable}, 답하면 안 되는 {first.n_negative})",
        f"- 임베딩: `{embedder_id}`, top_k={top_k}, 근거 토큰 예산={context_budget}, min_score={min_score}",
    ]
    if embed_calls is not None:
        lines.append(f"- 임베딩 호출: 새로 {embed_calls[0]}건, 캐시 {embed_calls[1]}건")
    lines += ["", "### 결과", comparison_table(results), "", "### 실패한 문제 ID"]
    for r in results:
        ids = failure_ids(r.report)
        lines.append(f"- {r.experiment.name}: {', '.join(ids) if ids else '없음'}")
    lines += ["", "### 바꾼 것 / 해석 / 다음", "- 바꾼 것(한 가지):", "- 해석:", "- 다음에 할 것:"]
    return "\n".join(lines)
