"""튜터 종단 평가 실행. 운영과 같은 조립(PostgreSQL 검색, 계획, 재순위화, 검사기, 하네스)에 문제를 하나씩 새 대화로 넣는다.

    python -m app.ai.eval.tutor_run --cases eval_data/private/cases-heldout.jsonl --corpus eval_data/private/pdf

로컬 PostgreSQL에 평가 전용 스키마(`eval_`로 시작)를 만들어 문서를 색인하고, 다시 실행하면 색인을 재사용한다.
모델 호출 비용이 든다. OPENAI_API_KEY 등은 .env에서 읽는다(PDF는 `uv sync --group eval`이 필요하다).

화면에는 수치와 문제 ID만 출력한다. 질문·답변·근거 본문이 든 결과는 `--out` 파일에만 쓴다(git에 올리지 않는다).
정답·충실 판정은 `--judge-model`이 하며, 사람이 확인한 결과가 아니다.
"""

import argparse
import json
import os
import re
import sys
from argparse import Namespace
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from alembic import command
from alembic.config import Config
from psycopg.rows import dict_row

from app.ai.eval.answers import CaseAnswer, eval_context, evaluate_one, summarize_answers
from app.ai.eval.cases import EvalCase, EvalDocument, load_cases, load_documents
from app.ai.eval.labeling import chunk_matches, validate_cases
from app.ai.eval.report import dataset_hash, git_revision
from app.ai.llm_calls import estimate_input_tokens
from app.ai.settings import load_chunking
from app.ai.tutor.aws_documentation import AWS_DOCUMENTATION_POLICY
from app.ai.tutor.nodes import SEARCH_TOOL_POLICY
from app.ai.tutor.runtime import TutorRuntime, assemble_tutor, get_tutor_runtime
from app.backend.admin.content_worker import process_content_job
from app.safety.harness.hooks import DailyUsage, HarnessHooks
from app.safety.harness.metering import GuardMeter
from app.safety.harness.rules import INITIAL_RULE_VERSIONS, RuleId
from app.safety.harness.store import load_rule_snapshot, seed_initial_rules

COURSE_ID = "eval-course"
USER_ID = "eval-user"
NO_LIMIT = 2_000_000_000  # 평가 중에 일일 상한(LIM-USER-01)에 걸리지 않게 둔다
_SCHEMA = re.compile(r"eval_[a-z0-9_]{1,57}")

CORRECT_PROMPT = """학습자의 질문, 기준 근거(교재 원문 발췌), 튜터의 답변이다. 답변이 질문에 올바르게 답했는지 판정해라.
- correct: 기준 근거와 모순 없이 질문의 핵심을 맞게 답함
- partial: 일부만 맞거나 중요한 내용이 빠짐
- incorrect: 틀리거나 질문과 무관하거나 기준 근거와 모순됨
JSON으로만 답해라: {{"verdict": "correct|partial|incorrect"}}

[질문]
{question}

[기준 근거]
{reference}

[답변]
{answer}"""

FAITHFUL_PROMPT = """튜터에게 준 근거 자료와 튜터의 답변이다. 답변의 모든 주장이 근거 자료에서 확인되는지 판정해라.
근거에 없는 사실, 수치, 서비스 이름이 하나라도 있으면 false다.
JSON으로만 답해라: {{"faithful": true|false, "unsupported": "근거에 없는 주장(없으면 빈 문자열)"}}

[근거 자료]
{evidence}

[답변]
{answer}"""


@dataclass(frozen=True)
class CaseRun:
    answer: CaseAnswer
    delivered_hit: bool | None  # answerable일 때: 답변 모델에 준 근거에 정답 구절이 있었는가
    delivered: tuple[str, ...]  # 답변 모델에 준 근거 본문. 답변 모델을 부르지 않았으면 비어 있다
    calls: tuple[dict, ...]  # llm_usage의 모델 호출(feature, 토큰, 비용)
    verdict: str | None = None  # correct | partial | incorrect
    faithful: bool | None = None
    unsupported: str | None = None


class _RecordingLLM:
    """답변 모델을 감싸 근거로 받은 청크를 기록한다."""

    def __init__(self, inner) -> None:
        self.inner, self.chunks = inner, []

    def generate(self, *, prompt, question, chunks, max_output_tokens):
        self.chunks = list(chunks)
        return self.inner.generate(
            prompt=prompt, question=question, chunks=chunks, max_output_tokens=max_output_tokens,
        )


def connect(schema: str) -> psycopg.Connection:
    return psycopg.connect(row_factory=dict_row, connect_timeout=5, options=f"-c search_path={schema},public")


def prepare_schema(schema: str) -> None:
    """평가 전용 스키마를 최신 마이그레이션까지 올린다. 로컬 DB와 `eval_` 스키마만 허용한다."""
    if not _SCHEMA.fullmatch(schema):
        raise ValueError("평가 스키마 이름은 eval_로 시작하는 소문자 식별자여야 합니다")
    with psycopg.connect(connect_timeout=5) as db:
        if db.info.host not in {"localhost", "127.0.0.1", "::1"} and not db.info.host.startswith("/"):
            raise ValueError("평가는 로컬 PostgreSQL에서만 실행합니다")
    config = Config("alembic.ini", cmd_opts=Namespace(x=[f"schema={schema}"]))
    config.set_main_option("path_separator", "os")
    command.upgrade(config, "head")


def setup_data(
    db: psycopg.Connection, documents: Sequence[EvalDocument], cases: Sequence[EvalCase], *,
    course_title: str, models: dict[str, str], token_limit: int | None = None,
) -> None:
    """과목, 단원, 사용자, 하네스 초기 규칙, 기능별 모델을 넣는다. 지난 실행의 사용량 기록은 지운다."""
    with db.transaction():
        seed_initial_rules(db, now=datetime.now(UTC), request_id="eval-setup")
        db.execute("TRUNCATE llm_usage")
        set_token_limit(db, token_limit)
        db.execute(
            "INSERT INTO courses (course_id, title) VALUES (%s, %s) "
            "ON CONFLICT (course_id) DO UPDATE SET title = excluded.title", (COURSE_ID, course_title),
        )
        db.execute(
            "INSERT INTO users (user_id, email, name, role, password_hash) "
            "VALUES (%s, 'eval-user@lms.test', '평가', 'learner', '!') ON CONFLICT DO NOTHING", (USER_ID,),
        )
        titles = {doc.unit_id: doc.title for doc in documents}
        unit_ids = sorted({*titles, *(u for case in cases for u in case.allowed_unit_ids)},
                          key=lambda u: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", u)])
        for order, unit_id in enumerate(unit_ids, start=1):
            db.execute(
                "INSERT INTO units (unit_id, course_id, sort_order, title, summary) VALUES (%s, %s, %s, %s, '') "
                "ON CONFLICT (unit_id) DO NOTHING", (unit_id, COURSE_ID, order, titles.get(unit_id, unit_id)),
            )
        version = db.execute("SELECT coalesce(max(config_version), 0) + 1 AS v FROM model_configs").fetchone()["v"]
        db.execute("INSERT INTO model_configs VALUES (%s, %s, 1000)", (version, NO_LIMIT))
        for model in dict.fromkeys(models.values()):
            input_price, output_price = price_per_1k(model)
            db.execute(
                "INSERT INTO llm_models VALUES (%s, 'eval', %s, %s) ON CONFLICT (model_id) DO UPDATE "
                "SET input_per_1k_usd = excluded.input_per_1k_usd, output_per_1k_usd = excluded.output_per_1k_usd",
                (model, input_price, output_price),
            )
        for feature, model in models.items():
            db.execute("INSERT INTO feature_models VALUES (%s, %s, %s)", (version, feature, model))


def set_token_limit(db: psycopg.Connection, token_limit: int | None) -> None:
    """LIM-TOKEN-01(요청당 토큰 상한)을 평가 스키마에서만 바꾼다. None이면 초기값, 0이면 끈다."""
    initial = next(rule for rule in INITIAL_RULE_VERSIONS if rule.rule_id == RuleId.LIM_TOKEN_01)
    enabled = initial.enabled if token_limit is None else token_limit > 0
    value = token_limit or initial.threshold_value
    db.execute(
        "UPDATE harness_rule_versions SET enabled = %s, threshold_value = %s WHERE rule_id = %s",
        (enabled, value, RuleId.LIM_TOKEN_01.value),
    )


def price_per_1k(model: str) -> tuple[float, float]:
    """LiteLLM의 가격표. 모르는 모델은 0으로 두고 실행할 때 알린다."""
    import litellm

    info = litellm.model_cost.get(model, {})
    return info.get("input_cost_per_token", 0) * 1000, info.get("output_cost_per_token", 0) * 1000


def index_documents(
    db: psycopg.Connection, documents: Sequence[EvalDocument], embedder, *, reindex: bool = False,
) -> int:
    """운영의 문서 처리 함수로 청킹·임베딩한다. 같은 임베딩 모델로 끝난 문서는 건너뛴다. 처리한 문서 수를 돌려준다."""
    chunking, processed = load_chunking(), 0
    for doc in documents:
        with db.transaction():
            row = db.execute(
                "SELECT status, embedding_model_id FROM document_versions WHERE doc_id = %s AND version = 1",
                (doc.doc_id,),
            ).fetchone()
            if not reindex and row and row["status"] == "completed" and row["embedding_model_id"] == embedder.model_id:
                continue
            file_name = f"{doc.doc_id}.{'pdf' if doc.format == 'pdf' else 'md'}"
            db.execute("INSERT INTO documents VALUES (%s, %s, %s) ON CONFLICT (doc_id) DO NOTHING",
                       (doc.doc_id, doc.unit_id, file_name))
            db.execute(
                "INSERT INTO document_versions (doc_id, version, title, s3_key, status, updated_at) "
                "VALUES (%s, 1, %s, 'eval', 'processing', now()) "
                "ON CONFLICT (doc_id, version) DO UPDATE SET status = 'processing'", (doc.doc_id, doc.title),
            )
            process_content_job(db, {
                "doc_id": doc.doc_id, "version": 1, "title": doc.title, "status": "processing",
                "source_text": list(doc.pages) if doc.pages else doc.text, "s3_version_id": None,
                "unit_id": doc.unit_id, "course_id": COURSE_ID, "file_name": file_name,
            }, embedder, chunking)
            done = db.execute(
                "SELECT status FROM document_versions WHERE doc_id = %s AND version = 1", (doc.doc_id,),
            ).fetchone()
            if done["status"] != "completed":
                raise RuntimeError(f"문서 색인에 실패했습니다: {doc.doc_id}")
            processed += 1
    return processed


def run_case(case: EvalCase, runtime: TutorRuntime, schema: str) -> CaseRun:
    """요청 하나를 라우터와 같은 방식으로 조립해 실행한다(대화 저장은 하지 않는다)."""
    ctx = eval_context(case, course_id=COURSE_ID, user_id=USER_ID)
    recorder = None
    try:
        with connect(schema) as db:
            snapshot = load_rule_snapshot(db)
            meter = GuardMeter(estimate_input_tokens)
            built = assemble_tutor(db, ctx, runtime, (), meter=meter)
            if built is None:
                raise RuntimeError("튜터 모델이나 검사기가 준비되지 않았습니다")
            checkers = built.hook_runtime
            recorder = _RecordingLLM(built.deps.llm)
            deps = replace(built.deps, llm=recorder, hooks_factory=lambda context: meter.bind(HarnessHooks(
                context, snapshot, daily_usage=DailyUsage(0, NO_LIMIT),
                tool_policies=(SEARCH_TOOL_POLICY, AWS_DOCUMENTATION_POLICY), registered_names=(),
                input_policy=checkers.input_policy, semantic_checker=checkers.semantic_checker,
                exam_semantic_checker=checkers.exam_semantic_checker,
                exam_request_policy=checkers.exam_request_policy,
            )))
            answer = evaluate_one(case, deps, course_id=COURSE_ID, user_id=USER_ID)
            if built.guard_failures:  # 운영에서는 503이다. 정책 차단으로 세지 않는다
                answer = replace(answer, status="error", error=f"검사기 판정 실패: {sorted(set(built.guard_failures))}")
            calls = db.execute(
                "SELECT feature, input_tokens, output_tokens, cost_usd FROM llm_usage WHERE request_id = %s",
                (ctx.request_id,),
            ).fetchall()
    except Exception as exc:  # 한 문제의 실패로 전체 실행을 버리지 않는다
        failed = CaseAnswer(case, "error", "answered" if case.kind == "answerable" else "not_found", None, (),
                            None, None, 0, 0, 0, 0.0, f"{type(exc).__name__}: {exc}")
        return CaseRun(failed, None, (), ())
    answer = as_not_answered_if_guide(answer)
    hit = None
    if case.kind == "answerable":
        hit = any(chunk_matches(chunk, gold) for chunk in recorder.chunks for gold in case.gold)
    return CaseRun(
        answer, hit, tuple(chunk["text"] for chunk in recorder.chunks),
        tuple({**call, "cost_usd": None if call["cost_usd"] is None else float(call["cost_usd"])} for call in calls),
    )


def as_not_answered_if_guide(answer: CaseAnswer) -> CaseAnswer:
    """안내 문구만 보낸 경우(인사, 진도, 범위 밖)는 answered로 오지만 답한 것으로 세지 않는다.

    근거로 답하면 반드시 인용이 있으므로(없으면 not_found) 인용 없는 answered는 안내 문구다.
    """
    if answer.status != "answered" or answer.cited_chunk_ids:
        return answer
    return replace(answer, status="not_found", citation_hit=None, keywords_found=None)


def _ask_judge(model: str, prompt: str) -> dict:
    import litellm

    reply = litellm.completion(
        model=model, messages=[{"role": "user", "content": prompt}], response_format={"type": "json_object"},
        timeout=60, num_retries=2,
    )
    return json.loads(reply.choices[0].message.content)


def judge(run: CaseRun, model: str, ask=_ask_judge) -> CaseRun:
    """답한 문제의 정답 여부(answerable)와 근거 충실도를 판정한다. 판정에 실패하면 값을 비워 둔다."""
    result = run.answer
    if result.status != "answered":
        return run
    updated = run
    if result.case.kind == "answerable":
        try:
            verdict = ask(model, CORRECT_PROMPT.format(
                question=result.case.question, reference="\n".join(g.quote for g in result.case.gold),
                answer=result.answer,
            )).get("verdict")
            if verdict in ("correct", "partial", "incorrect"):
                updated = replace(updated, verdict=verdict)
        except Exception as exc:
            print(f"판정 실패 {result.case.id}: {type(exc).__name__}", file=sys.stderr)
    if run.delivered:
        try:
            reply = ask(model, FAITHFUL_PROMPT.format(evidence="\n---\n".join(run.delivered), answer=result.answer))
            if isinstance(reply.get("faithful"), bool):
                updated = replace(updated, faithful=reply["faithful"], unsupported=reply.get("unsupported") or None)
        except Exception as exc:
            print(f"판정 실패 {result.case.id}: {type(exc).__name__}", file=sys.stderr)
    return updated


def summarize(runs: Sequence[CaseRun]) -> dict:
    report = summarize_answers([run.answer for run in runs])
    done = [run for run in runs if run.answer.status != "error"]
    usage = defaultdict(lambda: {"calls": 0, "inputTokens": 0, "outputTokens": 0, "costUsd": 0.0})
    for run in done:
        for call in run.calls:
            total = usage[call["feature"]]
            total["calls"] += 1
            total["inputTokens"] += call["input_tokens"] or 0
            total["outputTokens"] += call["output_tokens"] or 0
            total["costUsd"] += call["cost_usd"] or 0.0
    seconds = sorted(run.answer.seconds for run in done)
    hits = [run.delivered_hit for run in done if run.delivered_hit is not None]
    faithful = [run.faithful for run in done if run.faithful is not None]
    answerable = [run for run in runs if run.answer.case.kind == "answerable"]
    negative = [run for run in runs if run.answer.case.kind != "answerable"]

    def ids(selected) -> list[str]:
        return [run.answer.case.id for run in selected]

    return {
        "cases": report.n,
        "answerable": len(answerable),
        "shouldNotAnswer": len(negative),
        "statusAccuracy": report.status_accuracy,
        "falseBlockRate": report.false_block_rate,
        "wrongAnswerRate": report.wrong_answer_rate,
        "deliveredHitRate": sum(hits) / len(hits) if hits else None,
        "citationHitRate": report.citation_hit_rate,
        "verdicts": dict(Counter(run.verdict for run in runs if run.verdict)),
        "faithfulRate": sum(faithful) / len(faithful) if faithful else None,
        "medianSeconds": seconds[len(seconds) // 2] if seconds else None,
        "p95Seconds": report.p95_seconds,
        "costUsdPerRequest": sum(u["costUsd"] for u in usage.values()) / len(done) if done else None,
        "usageByFeature": dict(usage),
        "errors": report.errors,
        "failures": {
            "answerableNotAnswered": ids(r for r in answerable if r.answer.status != "answered"),
            "answeredButShouldNot": ids(r for r in negative if r.answer.status == "answered"),
            "goldNotDelivered": ids(r for r in answerable if r.delivered_hit is False),
            "partial": ids(r for r in runs if r.verdict == "partial"),
            "incorrect": ids(r for r in runs if r.verdict == "incorrect"),
            "unfaithful": ids(r for r in runs if r.faithful is False),
        },
    }


def case_record(run: CaseRun) -> dict:
    result = run.answer
    return {
        "id": result.case.id, "kind": result.case.kind, "question": result.case.question, "status": result.status,
        "answer": result.answer, "block": result.block, "error": result.error, "seconds": result.seconds,
        "cited": list(result.cited_chunk_ids), "citationHit": result.citation_hit, "deliveredHit": run.delivered_hit,
        "delivered": list(run.delivered), "calls": list(run.calls), "verdict": run.verdict,
        "faithful": run.faithful, "unsupported": run.unsupported,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m app.ai.eval.tutor_run", description="튜터 종단 평가")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", default="eval_data/private/tutor-eval.json", help="문제별 결과(JSON)")
    parser.add_argument("--schema", default="eval_tutor", help="평가 전용 DB 스키마(eval_로 시작)")
    parser.add_argument("--course-title", default="AWS SAA-C03 대비")
    parser.add_argument("--embedding-model", default="text-embedding-3-large")
    parser.add_argument("--embedding-dimension", type=int, default=1536)
    parser.add_argument("--answer-model", default="gpt-5.4-mini", help="답변과 검사기(feature tutor)")
    parser.add_argument("--plan-model", default="gpt-4o-mini", help="계획(feature tutor_rewrite)")
    parser.add_argument("--rerank-model", default="gpt-5.4-mini")
    parser.add_argument("--judge-model", default="gpt-4.1", help="빈 문자열이면 판정하지 않는다")
    parser.add_argument("--token-limit", type=int,
                        help="요청당 토큰 상한(LIM-TOKEN-01). 0은 끔, 생략하면 초기값")
    parser.add_argument("--aws-docs", action="store_true", help="AWS 공식 문서 조회를 켠다(기본은 끔)")
    parser.add_argument("--reindex", action="store_true", help="문서를 다시 색인한다(청킹 설정을 바꿨을 때)")
    parser.add_argument("--limit", type=int, help="앞에서부터 이 개수만 실행한다")
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv()
    args = parse_args(argv)
    # 문서와 질문은 같은 임베딩 모델을 써야 하므로 인자를 환경 변수보다 앞세운다
    os.environ["LMS_EMBEDDING_MODEL"] = args.embedding_model
    os.environ["LMS_EMBEDDING_DIMENSION"] = str(args.embedding_dimension)

    cases = load_cases(args.cases)
    documents = load_documents(args.corpus)
    problems = validate_cases(cases, documents)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2
    if args.limit:
        cases = cases[: args.limit]
    models = {"tutor": args.answer_model, "tutor_rewrite": args.plan_model, "tutor_rerank": args.rerank_model}
    for model in dict.fromkeys(models.values()):
        if price_per_1k(model) == (0, 0):
            print(f"가격표에 없는 모델이라 비용을 0으로 셉니다: {model}", file=sys.stderr)

    runtime = get_tutor_runtime()
    if not args.aws_docs:
        runtime = replace(runtime, aws_documentation=None)
    prepare_schema(args.schema)
    with connect(args.schema) as db:
        setup_data(
            db, documents, cases, course_title=args.course_title, models=models, token_limit=args.token_limit,
        )
        processed = index_documents(db, documents, runtime.embedder, reindex=args.reindex)
        chunks = db.execute("SELECT count(*) AS n FROM document_chunks").fetchone()["n"]
    print(f"색인: 새로 처리한 문서 {processed}건, 청크 {chunks}개", flush=True)

    def one(case: EvalCase) -> CaseRun:
        run = run_case(case, runtime, args.schema)
        if args.judge_model:
            run = judge(run, args.judge_model)
        print(".", end="", flush=True)
        return run

    with ThreadPoolExecutor(args.workers) as pool:
        runs = list(pool.map(one, cases))
    print()

    summary = summarize(runs)
    meta = {
        "commit": git_revision(), "dataset": dataset_hash(args.cases, args.corpus),
        "models": {**models, "judge": args.judge_model, "embedding": args.embedding_model},
        "config": {key: getattr(runtime.config, key) for key in (
            "top_k", "context_token_budget", "min_score", "keyword_search", "rewrite", "rerank", "rerank_candidates")},
        "tokenLimit": args.token_limit, "awsDocs": runtime.aws_documentation is not None, "chunks": chunks, "workers": args.workers,
        "ranAt": datetime.now(UTC).isoformat(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"meta": meta, "summary": summary, "cases": [case_record(run) for run in runs]},
        ensure_ascii=False, indent=2,
    ), encoding="utf-8")
    print(json.dumps({"meta": meta, "summary": summary}, ensure_ascii=False, indent=2))
    print(f"문제별 결과: {out}")
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
