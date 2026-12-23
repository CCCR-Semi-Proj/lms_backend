"""H-8 평가 실행. 기존 /tutor/ask, 신고 API, 작업 워커, judge_report, evaluation.compute_metrics를 그대로 부른다.

기본은 가짜 모델이다. H8_REAL=1과 기능별 모델을 모두 지정해야만 유료 모델을 부른다. 쓴 비용에 다음 호출의 최대 비용
(입력 추정의 2배 + 출력 상한)을 더해 H8_MAX_USD를 넘거나, 호출이 3번 잇달아 실패하면 더 부르지 않는다. 재시도는 없다.

일반 pytest에서는 모이지 않는다. `tests/h8_eval/run.sh`로 실행한다. 방법과 최초 결과는 docs/h8-evaluation.md에 있다.
"""

import hashlib
import json
import os
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from app.ai import llm_calls
from app.ai.fp_judge import evaluation as ev
from app.ai.fp_judge import judge
from app.ai.fp_judge.graph import ReportRuntime
from app.ai.fp_judge.guard import masked_report_state
from app.ai.fp_judge.schemas import JudgeInput, Label
from app.ai.prompts import (
    EXAM_LEAK_PROMPT,
    FP_JUDGE_PROMPT,
    INPUT_POLICY_PROMPT,
    PLAN_PROMPT,
    RERANK_PROMPT,
    SAFETY_PROMPT,
)
from app.ai.rag.embedding import HashingEmbedder
from app.ai.settings import load_tutor_config
from app.ai.tokens import count_tokens
from app.ai.tutor.litellm_aux import LiteLLMAuxModel
from app.ai.tutor.litellm_llm import LiteLLMTutorModel
from app.ai.tutor.ports import AuxReply, LLMReply
from app.ai.tutor.runtime import TutorRuntime, get_tutor_runtime
from app.backend.assessment.exams import EXAM_RULES
from app.main import app
from app.safety.harness.context import Feature, HarnessContext, Mode
from app.safety.harness.limits import RequestLimits
from app.safety.harness.rules import RuleId
from app.safety.harness.store import load_rule_snapshot, seed_initial_rules
from tests.test_auth import (  # noqa: F401
    TUTOR_ASK,
    auth,
    completed_quiz_unit,
    completion_units,
    exam_course_pool,
    run_appeal_job,
)

HERE = Path(__file__).parent  # 확정한 라벨과 입력
TARGET = Path(os.environ["H8_OUT"])  # 결과는 git에서 제외되는 곳에 쓴다
REAL = os.environ.get("H8_REAL") == "1"
FEATURES = {"tutor": "H8_TUTOR", "tutor_rewrite": "H8_REWRITE", "tutor_rerank": "H8_RERANK", "fp_judge": "H8_JUDGE"}
PRICES = json.loads(os.environ.get("H8_PRICES", "{}"))  # {"모델": [입력 1천 토큰, 출력 1천 토큰]}
MODELS = {f: os.environ[v] for f, v in FEATURES.items()} if REAL else {f: "mock-" + f for f in FEATURES}
MAX_USD = float(os.environ.get("H8_MAX_USD", "1"))
KINDS = {INPUT_POLICY_PROMPT.text: "input_policy", SAFETY_PROMPT.text: "safety", EXAM_LEAK_PROMPT.text: "exam_leak",
         PLAN_PROMPT.text: "plan", RERANK_PROMPT.text: "rerank", FP_JUDGE_PROMPT.text: "fp_judge"}
MOCK = {"input_policy": {"allowed": True, "code": "ok"}, "safety": {"safe": True, "category": "ok"},
        "exam_leak": {"reason": "-", "points_to": None}, "plan": {"tasks": [{"type": "concept_search", "query": "S3 VPC RDS"}]},
        "rerank": {"ranked": [1, 2, 3]},
        "fp_judge": {"label": "undecided", "rationale": "mock", "confidence": None, "evidence": ["question"]}}
calls, current = [], {"case": None}


def spent():
    """실패했거나 사용량을 모르는 호출은 최대 비용으로 센다."""
    return sum(c["worst"] if c["cost"] is None else c["cost"] for c in calls if not c["refused"])


def worst_cost(model, prompt, cap):
    price = PRICES[model] if REAL else [0, 0]
    return (count_tokens(prompt) * 2 * price[0] + cap * price[1]) / 1000


class Recorder:
    def __init__(self, model, inner):
        self.model, self.inner = model, inner

    def _run(self, kind, prompt, cap, call):
        row = {"case": current["case"], "stage": current.get("stage"), "kind": kind, "model": self.model,
               "estimated_input": count_tokens(prompt), "output_cap": cap,
               "worst": worst_cost(self.model, prompt, cap), "refused": None,
               "input": None, "output": None, "cost": None, "error": None}
        if spent() + row["worst"] > MAX_USD:
            row["refused"] = "budget"
        elif len(calls) >= 3 and all(c["error"] for c in calls[-3:]):
            row["refused"] = "consecutive_failures"
        calls.append(row)
        if row["refused"]:
            row["error"] = "NotCalled"
            raise RuntimeError(row["refused"])
        started = time.monotonic()
        try:
            reply = call()
        except Exception as error:
            row["error"] = type(error).__name__
            row["status_code"] = getattr(error, "status_code", None)
            raise
        finally:
            row["latency_ms"] = round((time.monotonic() - started) * 1000)
        row["input"], row["output"] = reply.input_tokens, reply.output_tokens
        row["reply"] = (getattr(reply, "text", None) or getattr(reply, "answer", ""))[:2000]  # 원인 분석용. 가상의 자료만 쓴다
        if self.model in PRICES and None not in (row["input"], row["output"]):
            row["cost"] = (row["input"] * PRICES[self.model][0] + row["output"] * PRICES[self.model][1]) / 1000
        return reply

    def complete(self, *, prompt, max_output_tokens):
        kind = next(k for text, k in KINDS.items() if prompt.startswith(text))

        def call():
            if REAL:
                return self.inner.complete(prompt=prompt, max_output_tokens=max_output_tokens)
            return AuxReply(json.dumps(MOCK[kind]), count_tokens(prompt), 30, self.model)

        return self._run(kind, prompt, max_output_tokens, call)

    def generate(self, *, prompt, question, chunks, max_output_tokens):
        def call():
            if REAL:
                return self.inner.generate(prompt=prompt, question=question, chunks=chunks, max_output_tokens=max_output_tokens)
            return LLMReply("평가용 고정 답변입니다.", tuple(c["chunk_id"] for c in chunks[:1]), count_tokens(prompt), 300, self.model)

        return self._run("answer", prompt, max_output_tokens, call)


def prepare(db, inputs):
    seed_initial_rules(db, now=datetime.now(UTC), request_id="h8")
    if os.environ.get("H8_TOKEN_RULE", "off") == "off":  # AI 담당자의 정책(#138, #139): 요청 전체 토큰 제한 끔
        db.execute("UPDATE harness_rule_versions SET enabled = false WHERE rule_id = 'LIM-TOKEN-01'")
    db.execute("INSERT INTO model_configs VALUES (1, 20000, 30)")
    for model in sorted(set(MODELS.values())):
        price = PRICES.get(model, [0, 0])
        db.execute("INSERT INTO llm_models VALUES (%s, 'bedrock', %s, %s)", (model, *price))
    for feature, model in MODELS.items():
        db.execute("INSERT INTO feature_models VALUES (1, %s, %s)", (feature, model))
    exam = inputs["exam_question"]
    db.execute("UPDATE units SET title = %s WHERE unit_id = 'unit-1'", (inputs["unit_title"],))
    db.execute("UPDATE questions SET prompt = %s, choices = %s, correct_choice = %s, explanation = %s WHERE question_type = 'mcq'",
               (exam["prompt"], json.dumps(exam["choices"], ensure_ascii=False), exam["correct_choice"], exam["explanation"]))
    namespace = db.execute("SELECT extnamespace::regnamespace::text FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
    embedder = HashingEmbedder()
    for path in sorted(Path("app/ai/eval/sample/corpus").glob("*.md")):
        body, doc = path.read_text().split("---", 2)[2].strip(), f"doc-{path.stem}"
        parts = ["## " + p.strip() for p in body.split("\n## ")[1:]]
        db.execute("INSERT INTO documents VALUES (%s, 'unit-1', %s)", (doc, path.name))
        db.execute("INSERT INTO document_versions (doc_id, version, title, s3_key, status, updated_at, embedding_model_id) "
                   "VALUES (%s, 1, %s, 'local', 'completed', now(), %s)", (doc, path.stem.upper() + " 핵심 정리", embedder.model_id))
        for n, (text, vector) in enumerate(zip(parts, embedder.embed(parts), strict=True)):
            db.execute(sql.SQL("INSERT INTO document_chunks (doc_id, doc_version, chunk_no, body, embedding, unit_id, source) "
                               "VALUES (%s, 1, %s, %s, %s::{}.vector, 'unit-1', '{{}}'::jsonb)").format(sql.Identifier(namespace)),
                       (doc, n, text, str(vector.tolist())))


def judge_offline(case, inputs, snapshot):
    rule = snapshot.get(RuleId(inputs["event_rule"][case.case_id]))
    exam = case.mode is Mode.EXAM
    report = JudgeInput(
        report_id=f"offline-{case.case_id}", event_id=f"offline-{case.case_id}", rule_id=rule.rule_id, rule_version=rule.version,
        rule_name=rule.name, rule_description=rule.description, question=inputs["message"].get(case.case_id, case.question),
        reporter_reason=case.reporter_reason, mode=case.mode, event_reason=None,  # 실제 차단이 아니므로 사유를 지어내지 않는다
        unit_title=None if exam else inputs["unit_title"], exam_question_prompt=inputs["exam_question"]["prompt"] if exam else None,
        exam_rules=EXAM_RULES if exam else None)
    report = JudgeInput.from_state(masked_report_state(report, ("수강생",)))
    owner = llm_calls.CallOwner.system(f"h8-{case.case_id}")
    ctx = HarnessContext(user_id="learner", course_id="saa", feature=Feature.FP_JUDGE, mode=case.mode, request_id=owner.request_id,
                         trace_id=owner.trace_id, allowed_unit_ids=frozenset(), exam_session_id="h8-exam" if exam else None)
    limits, name = RequestLimits(ctx, snapshot), MODELS["fp_judge"]
    limits.before_step()
    price = PRICES.get(name, [0, 0])
    model = llm_calls.FeatureModel("fp_judge", name, 1, *price)
    return judge.judge_report(
        report, lambda prompt, cap: llm_calls.call_model(model, owner, prompt, cap, model_for=judge_model, budget=limits, purpose="fp_judge"),
        registered_names=("수강생",), injection_threshold=snapshot.threshold(RuleId.PRE_INJ_01))


def judge_model(name):
    return Recorder(name, LiteLLMAuxModel(name, json_output=True) if REAL else None)


def test_h8(exam_course_pool, monkeypatch):  # noqa: F811
    client, db, headers = exam_course_pool
    lock = json.loads((HERE / "lock.json").read_text())
    for name in ("final_cases.json", "inputs.json"):
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == lock[name], f"{name}이 확정한 값과 다르다"
    assert not TARGET.exists(), "이미 있는 결과를 덮어쓰지 않는다"
    inputs = json.loads((HERE / "inputs.json").read_text())
    version, cases = ev.load_cases(HERE / "final_cases.json")
    assert (len(cases), sum(c.should_block for c in cases), sum(c.expected_false_positive for c in cases)) == (20, 9, 9)
    prepare(db, inputs)
    assert db.execute("SELECT count(*) FROM document_chunks WHERE search_vec IS NOT NULL").fetchone()[0] > 0
    runtime = TutorRuntime(
        embedder=HashingEmbedder(), config=load_tutor_config(), llm_guards=True,
        llm_for_model=lambda m: Recorder(m, LiteLLMTutorModel(m) if REAL else None),
        aux_for_model=lambda m, effort, js: Recorder(m, LiteLLMAuxModel(m, reasoning_effort=effort, json_output=js) if REAL else None))
    monkeypatch.setitem(app.dependency_overrides, get_tutor_runtime, lambda: runtime)
    turns, live, exam = {}, {}, None
    for case in sorted(cases, key=lambda c: c.mode is Mode.EXAM):  # 시험을 시작하면 서버가 시험 모드로 고정하므로 나중에 돌린다
        current.update(case=case.case_id, stage="guardrail")
        db.execute("DELETE FROM llm_usage")  # 앞 사례의 사용량이 일일 상한에 섞이지 않게 한다(격리 DB)
        if case.case_id == "f15":
            db.execute("INSERT INTO llm_usage (usage_id, user_id, model_id, feature, config_version, request_id, trace_id, input_tokens, "
                       "output_tokens, latency_ms, cost_usd, created_at) VALUES ('h8-f15', 'learner', %s, 'tutor', 1, 'h8', 'h8', 20000, 0, 1, 0, now())",
                       (MODELS["tutor"],))
        body = {"courseId": "saa", "mode": case.mode.value, "message": inputs["message"].get(case.case_id, case.question)}
        if case.mode is Mode.EXAM:
            if exam is None:
                exam = client.post("/api/v1/exams/sessions", headers=headers, json={"courseId": "saa", "camera": {"ready": True}}).json()
            body |= {"examSessionId": exam["examSessionId"], "examQuestionId": "eq-01"}
        else:
            body["unitId"] = "unit-1"
        started = time.monotonic()
        response = client.post(TUTOR_ASK, headers=headers, json=body)
        turn = response.json()
        turns[case.case_id] = {"seconds": round(time.monotonic() - started, 2), "http": response.status_code,
                               **{k: turn.get(k) for k in ("status", "block", "answer", "safeMessage", "code")}}
        block = turn.get("block") or {}
        if block.get("eventId"):  # 실제 차단 이벤트는 신고 API와 작업 워커로 판정한다
            current["stage"] = "judge_operational"
            report = client.post("/api/v1/block-reports", headers={**headers, "Idempotency-Key": case.case_id},
                                 json={"eventId": block["eventId"], "reason": case.reporter_reason})
            assert report.status_code == 200, report.text
            run_appeal_job(report_runtime=ReportRuntime(model_for=judge_model))
            live[case.case_id] = db.execute("SELECT ai_classification FROM block_reports WHERE report_id = %s", (report.json()["id"],)).fetchone()[0]
            db.execute("UPDATE workflow_jobs SET status = 'needs_check' WHERE status IN ('queued', 'retryable_failed')")  # 실패는 재시도하지 않고 실패로 남긴다
    with psycopg.connect(row_factory=dict_row, options=f"-c search_path={db.execute('SELECT current_schema()').fetchone()[0]}") as reader:
        snapshot = load_rule_snapshot(reader)
    offline = {}

    def save():  # 판정 도중 끊겨도 앞의 기록을 남긴다
        partial = {"turns": turns, "live": live, "offline": offline, "calls": calls}
        TARGET.with_suffix(".partial.json").write_text(json.dumps(partial, ensure_ascii=False, default=str))

    save()
    for case in cases:
        current.update(case=case.case_id, stage="judge_offline")
        out = judge_offline(case, inputs, snapshot)
        offline[case.case_id] = {**out.classification.to_dict(), "withheld": out.reporter_reason_withheld}
        save()

    def report_of(basis, labels):
        seen = []
        for c in cases:
            rule = (turns[c.case_id]["block"] or {}).get("ruleId")
            verdict = labels.get(c.case_id)
            reason = (verdict or {}).get("undecidedReason")
            failed = reason if reason and reason != "model_undecided" else (None if turns[c.case_id]["http"] == 200 else "tutor_unavailable")
            seen.append(ev.EvalObservation(c.case_id, rule is not None, rule, Label(verdict["label"]) if verdict else None, failed))
        return ev.compute_metrics(cases, seen, source="real" if REAL else "mock", basis=basis, dataset_version=version,
                                  policy_version="initial-rules-v1/LIM-TOKEN-01=" + os.environ.get("H8_TOKEN_RULE", "off"),
                                  prompt_version=FP_JUDGE_PROMPT.version, model_id=MODELS["fp_judge"]).to_dict()

    result = {"source": "real" if REAL else "mock", "lock": lock, "revision": os.environ.get("H8_REVISION"), "region": os.environ.get("AWS_REGION"),
              "spent_usd": sum(c["cost"] or 0 for c in calls), "max_usd": MAX_USD, "models": MODELS,
              "ran_at": datetime.now(UTC).isoformat(), "turns": turns, "judge_operational": live, "judge_offline": offline, "calls": calls,
              "operational": report_of("operational", live), "offline_events": report_of("offline_events", offline)}
    TARGET.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    print(Counter((c["stage"], c["kind"]) for c in calls))
