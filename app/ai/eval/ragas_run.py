# /// script
# requires-python = ">=3.11"
# dependencies = ["ragas==0.4.4", "openai", "python-dotenv"]
# ///
"""tutor_run 결과를 RAGAS 지표로 채점한다.

    uv run --script app/ai/eval/ragas_run.py --results eval_data/private/tutor-eval.json \\
        --references eval_data/private/references-heldout.jsonl --out eval_data/private/ragas.json

ragas는 서비스 의존성과 버전이 충돌하므로 프로젝트에 넣지 않고 이 파일의 머리말로 따로 설치한다
(버전 고정: ragas_run.py.lock). 결과 파일에는 문제 ID와 점수만 남고 질문·답변·근거 본문은 남지 않는다.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness")


def merge_results(paths: list[str]) -> tuple[dict, dict[str, dict]]:
    """여러 실행 결과를 합친다(실패한 문제만 다시 돌린 경우). 오류가 아닌 결과가 오류를 덮는다."""
    meta: dict | None = None
    cases: dict[str, dict] = {}
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        current = data["meta"]
        if meta is None:
            meta = current
        elif current["models"]["tutor"] != meta["models"]["tutor"]:
            raise ValueError(f"답변 모델이 다른 결과는 합칠 수 없습니다: {path}")
        for case in data["cases"]:
            if case["status"] != "error" or case["id"] not in cases:
                cases[case["id"]] = case
    if meta is None:
        raise ValueError("결과 파일이 없습니다")
    return meta, cases


def load_references(path: str) -> dict[str, str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {row["id"]: row["reference_answer"] for row in map(json.loads, filter(str.strip, lines))}


def select(cases: dict[str, dict], references: dict[str, str]) -> tuple[list[dict], dict]:
    """근거를 받아 답한 문제만 채점한다. 빠진 문제의 수를 함께 알려 점수만 보고 비교하지 않게 한다."""
    answerable = [c for c in cases.values() if c["kind"] == "answerable"]
    answered = [c for c in answerable if c["status"] == "answered" and c["delivered"]]
    scored = [c for c in answered if c["id"] in references]
    counts = {
        "answerable": len(answerable), "answered": len(answered), "scored": len(scored),
        "errors": sum(c["status"] == "error" for c in answerable),
        "missingReference": len(answered) - len(scored),
    }
    return scored, counts


def fingerprint(case: dict, reference: str) -> str:
    """답변, 근거, 모범 답안 중 하나라도 바뀌면 이전 점수를 다시 쓰지 않는다."""
    raw = json.dumps([case["question"], case["answer"], case["delivered"], reference], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def summarize(rows: list[dict]) -> dict:
    out = {}
    for metric in METRICS:
        values = [row["scores"][metric] for row in rows if row["scores"].get(metric) is not None]
        out[metric] = {
            "mean": sum(values) / len(values) if values else None,
            "n": len(values),
            "failed": len(rows) - len(values),
        }
    return out


def build_scorers(judge_model: str, embedding_model: str) -> dict:
    from openai import AsyncOpenAI
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness, AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness,
    )

    client = AsyncOpenAI(max_retries=6, timeout=120)
    llm = llm_factory(judge_model, client=client, max_tokens=8192)
    embeddings = embedding_factory("openai", model=embedding_model, client=client)
    faithfulness, precision, recall = Faithfulness(llm=llm), ContextPrecision(llm=llm), ContextRecall(llm=llm)
    relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)
    correctness = AnswerCorrectness(llm=llm, embeddings=embeddings)
    return {
        "faithfulness": lambda c, ref: faithfulness.ascore(
            user_input=c["question"], response=c["answer"], retrieved_contexts=c["delivered"]),
        "answer_relevancy": lambda c, ref: relevancy.ascore(user_input=c["question"], response=c["answer"]),
        "context_precision": lambda c, ref: precision.ascore(
            user_input=c["question"], reference=ref, retrieved_contexts=c["delivered"]),
        "context_recall": lambda c, ref: recall.ascore(
            user_input=c["question"], retrieved_contexts=c["delivered"], reference=ref),
        "answer_correctness": lambda c, ref: correctness.ascore(
            user_input=c["question"], response=c["answer"], reference=ref),
    }


async def score(cases: list[dict], references: dict[str, str], scorers: dict, previous: dict, concurrency: int) -> list[dict]:
    gate = asyncio.Semaphore(concurrency)
    rows = []

    async def one(row: dict, case: dict, metric: str) -> None:
        async with gate:
            try:
                row["scores"][metric] = float((await scorers[metric](case, references[case["id"]])).value)
            except Exception as exc:  # 한 건의 실패로 전체 채점을 버리지 않는다
                row["scores"][metric] = None
                print(f"채점 실패 {case['id']} {metric}: {type(exc).__name__}", file=sys.stderr)

    jobs = []
    for case in cases:
        key = fingerprint(case, references[case["id"]])
        old = previous.get(case["id"], {})
        kept = old.get("scores", {}) if old.get("fingerprint") == key else {}
        row = {"id": case["id"], "fingerprint": key, "scores": {k: v for k, v in kept.items() if v is not None}}
        rows.append(row)
        jobs += [one(row, case, metric) for metric in METRICS if metric not in row["scores"]]
    await asyncio.gather(*jobs)
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="tutor_run 결과의 RAGAS 채점")
    parser.add_argument("--results", nargs="+", required=True, help="tutor_run의 --out 파일. 여러 개면 합친다")
    parser.add_argument("--references", required=True, help="모범 답안 JSONL(id, reference_answer)")
    parser.add_argument("--out", default="eval_data/private/ragas.json")
    parser.add_argument("--judge-model", default="gpt-5.4-mini", help="OpenAI 채점 모델")
    parser.add_argument("--embedding-model", default="text-embedding-3-large")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--limit", type=int, help="앞에서부터 이 개수만 채점한다")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from importlib.metadata import version

    from dotenv import load_dotenv

    args = parse_args(argv)
    load_dotenv(Path.cwd() / ".env")
    source, cases = merge_results(args.results)
    references = load_references(args.references)
    selected, counts = select(cases, references)
    selected = selected[: args.limit] if args.limit else selected
    counts["scored"] = len(selected)
    if not selected:
        print("채점할 문제가 없습니다(답한 문제와 모범 답안의 ID를 확인하세요)", file=sys.stderr)
        return 2
    meta = {
        "answerModel": source["models"]["tutor"], "judgeModel": args.judge_model,
        "embeddingModel": args.embedding_model, "ragas": version("ragas"),
        "dataset": source.get("dataset"), "commit": source.get("commit"),
    }
    out = Path(args.out)
    previous = {}
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        if all(old["meta"].get(k) == meta[k] for k in ("answerModel", "judgeModel", "embeddingModel", "ragas")):
            previous = {row["id"]: row for row in old["cases"]}
    scorers = build_scorers(args.judge_model, args.embedding_model)
    rows = asyncio.run(score(selected, references, scorers, previous, args.concurrency))
    summary = {**counts, "metrics": summarize(rows)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "summary": summary, "cases": rows}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps({"meta": meta, "summary": summary}, ensure_ascii=False, indent=2))
    return 1 if any(m["failed"] for m in summary["metrics"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
