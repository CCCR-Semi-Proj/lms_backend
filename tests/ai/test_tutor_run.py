"""튜터 종단 평가 실행(tutor_run). 로컬 PostgreSQL에 평가 스키마를 만들고 가짜 모델로 돌린다."""

from uuid import uuid4

import psycopg
import pytest
from psycopg import sql

from app.ai.eval import tutor_run
from app.ai.eval.cases import EvalCase, GoldPassage, load_documents
from app.ai.rag.embedding import HashingEmbedder
from app.ai.tutor.models import TutorConfig
from app.ai.tutor.ports import AuxReply, LLMReply
from app.ai.tutor.runtime import TutorRuntime
from app.safety.harness.hooks import PolicyDecision
from app.safety.harness.output_checks import SemanticVerdict

MODELS = {"tutor": "fake-answer", "tutor_rewrite": "fake-plan"}


class FakeAnswer:
    def generate(self, *, prompt, question, chunks, max_output_tokens):
        return LLMReply("S3 객체는 버킷에 저장합니다.", (chunks[0]["chunk_id"],), 100, 20, "fake-answer")


class FakePlan:
    def complete(self, *, prompt, max_output_tokens):
        if "점심" in prompt.rsplit("[말]", 1)[-1]:
            return AuxReply('{"tasks": [{"type": "guide", "reason": "out_of_scope"}]}', 50, 10, "fake-plan")
        return AuxReply('{"tasks": [{"type": "concept_search", "query": "S3 객체"}]}', 50, 10, "fake-plan")


@pytest.fixture
def schema():
    name = "eval_test_" + uuid4().hex[:16]
    yield name
    with psycopg.connect(autocommit=True, connect_timeout=5) as db:
        db.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(name)))


def fake_runtime() -> TutorRuntime:
    return TutorRuntime(
        embedder=HashingEmbedder(), config=TutorConfig(keyword_search=True, rewrite=True),
        llm_for_model=lambda model_id: FakeAnswer(),
        aux_for_model=lambda model_id, effort, json_output: FakePlan(),
        input_policy=lambda ctx, message: PolicyDecision(True),
        semantic_checker=lambda text: SemanticVerdict(True),
    )


def test_runs_cases_through_the_service_assembly_and_keeps_the_index(schema):
    documents = load_documents("app/ai/eval/sample/corpus")
    units = tuple(sorted({d.unit_id for d in documents}))
    s3 = next(d for d in documents if d.doc_id == "doc-s3")
    gold = GoldPassage("doc-s3", next(line for line in s3.text.splitlines() if "5TB" in line).strip())
    cases = [
        EvalCase("ok", "answerable", "S3 객체의 최대 크기는?", units, (gold,)),
        EvalCase("off", "not_found", "오늘 점심 뭐 먹지", units),
    ]
    runtime = fake_runtime()
    tutor_run.prepare_schema(schema)
    with tutor_run.connect(schema) as db:
        tutor_run.setup_data(db, documents, cases, course_title="AWS", models=MODELS)
        assert tutor_run.index_documents(db, documents, runtime.embedder) == len(documents)
        assert tutor_run.index_documents(db, documents, runtime.embedder) == 0  # 다시 돌리면 색인을 재사용한다

    runs = [tutor_run.run_case(case, runtime, schema) for case in cases]
    answered, off = runs

    assert answered.answer.status == "answered", answered.answer.error or answered.answer.block
    assert answered.delivered and answered.delivered_hit is not None
    assert {call["feature"] for call in answered.calls} == {"tutor", "tutor_rewrite"}
    # 안내 문구만 보낸 것은 답한 것으로 세지 않는다
    assert off.answer.status == "not_found" and off.answer.answer and off.delivered == ()

    judged = tutor_run.judge(answered, "fake-judge", ask=lambda model, prompt: {"verdict": "correct", "faithful": True})
    summary = tutor_run.summarize([judged, off])
    assert summary["statusAccuracy"] == 1.0
    assert summary["verdicts"] == {"correct": 1} and summary["faithfulRate"] == 1.0
    assert summary["errors"] == 0


def test_token_limit_is_changed_only_in_the_evaluation_schema(schema):
    tutor_run.prepare_schema(schema)
    query = "SELECT enabled, threshold_value FROM harness_rule_versions WHERE rule_id = 'LIM-TOKEN-01'"
    with tutor_run.connect(schema) as db:
        tutor_run.setup_data(db, [], [], course_title="AWS", models=MODELS)
        initial = db.execute(query).fetchone()
        for limit, expected in ((0, (False, initial["threshold_value"])), (12000, (True, 12000)),
                                (None, (initial["enabled"], initial["threshold_value"]))):
            tutor_run.setup_data(db, [], [], course_title="AWS", models=MODELS, token_limit=limit)
            row = db.execute(query).fetchone()
            assert (row["enabled"], row["threshold_value"]) == expected


@pytest.mark.parametrize("name", ["public", "lms_mvp", "eval", "eval_X", "eval_a; drop"])
def test_refuses_schemas_outside_the_evaluation_prefix(name):
    with pytest.raises(ValueError):
        tutor_run.prepare_schema(name)
