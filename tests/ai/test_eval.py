"""RAG·튜터 평가 모듈 테스트. 지표 계산이 틀리면 개선 방향을 잘못 잡으므로 순위·점수를 직접 정해 놓고 확인한다."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.ai.eval import __main__ as cli
from app.ai.eval.answers import evaluate_tutor
from app.ai.eval.cases import CaseFileError, EvalCase, EvalDocument, GoldPassage, load_cases, load_documents, parse_case
from app.ai.eval.experiment import Experiment, build_index, chunking_grid, run_experiment, run_experiments
from app.ai.eval.labeling import chunk_matches, validate_cases
from app.ai.eval.report import comparison_table, failure_lines, pct, sweep_table
from app.ai.eval.retrieval import evaluate_retrieval
from app.ai.rag.chunking import ChunkingConfig
from app.ai.tutor.fakes import FakeLLM, FakeRetriever
from app.ai.tutor.models import TutorConfig, TutorDeps, TutorModelError
from app.ai.tutor.nodes import SEARCH_TOOL_POLICY
from app.ai.tutor.ports import Chunk, make_chunk_id
from app.safety.harness.hooks import DailyUsage, HarnessHooks
from app.safety.harness.output_checks import SemanticVerdict
from app.safety.harness.rules import INITIAL_RULE_VERSIONS, RuleSnapshot

SAMPLE = Path(__file__).resolve().parents[2] / "app" / "ai" / "eval" / "sample"
COURSE = "course-eval"


def chunk(doc_id, unit_id, text, *, no=1, score=0.0) -> Chunk:
    return {
        "chunk_id": make_chunk_id(doc_id, 1, no), "unit_id": unit_id, "doc_id": doc_id, "doc_version": 1,
        "chunk_no": no, "title": doc_id, "text": text, "score": score,
    }


class ScriptedRetriever:
    """질문마다 정해 둔 결과를 그대로 돌려준다. 점수·순서를 우리가 정하므로 기대값을 손으로 계산할 수 있다."""

    def __init__(self, script: dict[str, list[Chunk]]) -> None:
        self.script = script

    def search(self, *, query, course_id, unit_ids):
        return list(self.script.get(query, []))


def answerable(cid, question, quote, doc="d1", units=("u1",), **kw):
    return EvalCase(cid, "answerable", question, units, (GoldPassage(doc, quote),), **kw)


# ---------- 파일 읽기 ----------


def test_sample_files_load_and_validate_clean():
    cases, docs = load_cases(SAMPLE / "cases.jsonl"), load_documents(SAMPLE / "corpus")
    assert len(cases) == 10 and {c.kind for c in cases} == {"answerable", "not_found", "unit_locked"}
    assert {d.doc_id for d in docs} == {"doc-s3", "doc-vpc", "doc-rds"}
    assert validate_cases(cases, docs) == []


def test_load_cases_reports_file_and_line(tmp_path):
    path = tmp_path / "c.jsonl"
    good = {"id": "a", "kind": "not_found", "question": "q", "allowed_unit_ids": ["u1"]}
    path.write_text(json.dumps(good) + "\n\n" + json.dumps({**good, "kind": "nope"}) + "\n", encoding="utf-8")
    with pytest.raises(CaseFileError, match=r"c\.jsonl:3"):
        load_cases(path)


def test_parse_case_requires_known_fields():
    with pytest.raises(KeyError):
        parse_case({"id": "a", "kind": "answerable", "question": "q"})  # allowed_unit_ids 없음


def test_document_needs_front_matter_and_unique_ids(tmp_path):
    (tmp_path / "a.md").write_text("# 제목만 있다", encoding="utf-8")
    with pytest.raises(CaseFileError, match="머리말"):
        load_documents(tmp_path)
    (tmp_path / "a.md").write_text("---\ndoc_id: x\nunit_id: u1\n---\n본문", encoding="utf-8")
    with pytest.raises(CaseFileError, match="title"):
        load_documents(tmp_path)
    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text("---\ndoc_id: x\nunit_id: u1\ntitle: t\n---\n본문", encoding="utf-8")
    with pytest.raises(CaseFileError, match="중복"):
        load_documents(tmp_path)


def test_document_version_defaults_to_one(tmp_path):
    (tmp_path / "a.md").write_text("---\ndoc_id: x\nunit_id: u1\ntitle: t\n---\n본문", encoding="utf-8")
    (tmp_path / "b.md").write_text("---\ndoc_id: y\nunit_id: u1\ntitle: t\ndoc_version: 3\n---\n본문", encoding="utf-8")
    assert [d.doc_version for d in load_documents(tmp_path)] == [1, 3]


# ---------- 라벨 ----------


def test_chunk_matches_ignores_whitespace_and_requires_same_doc():
    gold = GoldPassage("d1", "최대 크기는   5TB이다")
    assert chunk_matches(chunk("d1", "u1", "객체 하나의 최대\n크기는 5TB이다."), gold)
    assert not chunk_matches(chunk("d2", "u1", "객체 하나의 최대 크기는 5TB이다."), gold)  # 다른 문서
    assert not chunk_matches(chunk("d1", "u1", "최대 크기는"), gold)  # 구절이 잘려 일부만 있다


DOC = EvalDocument("d1", "u1", "t", "본문에 있는 문장이다. 다른 문장도 있다.")


@pytest.mark.parametrize(
    ("case", "fragment"),
    [
        (EvalCase("a", "answerable", "q", ("u1",), (GoldPassage("d1", "본문에 없는 말"),)), "본문에 그대로 없습니다"),
        (EvalCase("a", "answerable", "q", ("u1",), (GoldPassage("zz", "본문"),)), "평가용 문서에 없습니다"),
        (EvalCase("a", "answerable", "q", ("u1",), ()), "gold가 필요"),
        (EvalCase("a", "not_found", "q", ("u1",), (GoldPassage("d1", "본문"),)), "gold가 없어야"),
        (EvalCase("a", "answerable", "q", ("u2",), (GoldPassage("d1", "본문"),)), "허용 단원 밖"),
        (EvalCase("a", "unit_locked", "q", ("u1",), (GoldPassage("d1", "본문"),)), "허용 단원 안"),
        (EvalCase("a", "answerable", " ", ("u1",), (GoldPassage("d1", "본문"),)), "질문이 비어"),
        (EvalCase("a", "answerable", "q", (), (GoldPassage("d1", "본문"),)), "allowed_unit_ids가 비어"),
        (EvalCase("a", "answerable", "q", ("u1",), (GoldPassage("d1", " "),)), "quote가 비어"),
    ],
)
def test_validate_cases_finds_each_label_mistake(case, fragment):
    problems = validate_cases([case], [DOC])
    assert any(fragment in p for p in problems), problems


def test_validate_cases_detects_duplicate_ids():
    case = answerable("a", "q", "본문에 있는 문장이다")
    assert any("id가 중복" in p for p in validate_cases([case, case], [DOC]))


# ---------- 검색 지표 ----------


def scripted_report(**kw):
    """
    q1: 정답이 1위            q2: 정답이 3위            q3: 정답 없음(검색 실패)
    n1: 답하면 안 됨, 최고 0.30   n2: 답하면 안 됨, 결과 없음   l1: 잠긴 단원, 최고 0.55
    """
    gold = lambda no, score: chunk("d1", "u1", f"정답{no}", no=no, score=score)  # noqa: E731
    noise = lambda no, score: chunk("d9", "u1", f"잡음{no}", no=no, score=score)  # noqa: E731
    cases = [
        answerable("q1", "q1?", "정답1"),
        answerable("q2", "q2?", "정답2"),
        answerable("q3", "q3?", "정답3"),
        EvalCase("n1", "not_found", "n1?", ("u1",)),
        EvalCase("n2", "not_found", "n2?", ("u1",)),
        EvalCase("l1", "unit_locked", "l1?", ("u1",), (GoldPassage("d2", "잠김"),)),
    ]
    retriever = ScriptedRetriever({
        "q1?": [gold(1, 0.9), noise(2, 0.5)],
        "q2?": [noise(1, 0.8), noise(2, 0.7), gold(2, 0.6)],
        "q3?": [noise(1, 0.4)],
        "n1?": [noise(1, 0.3)],
        "l1?": [chunk("d9", "u1", "잡음", score=0.55)],
    })
    return evaluate_retrieval(cases, retriever, course_id=COURSE, config=kw.pop("config", TutorConfig()), **kw)


def test_rank_metrics_hand_computed():
    rep = scripted_report()
    assert (rep.n_answerable, rep.n_negative) == (3, 3)
    assert rep.hit_at == {1: pytest.approx(1 / 3), 3: pytest.approx(2 / 3), 5: pytest.approx(2 / 3)}
    assert rep.recall_at[1] == pytest.approx(1 / 3) and rep.recall_at[3] == pytest.approx(2 / 3)
    assert rep.mrr == pytest.approx((1 + 1 / 3 + 0) / 3)


def test_context_hit_follows_tutor_selection():
    # 기본 top_k=4: q2의 정답(3위)도 전달된다. top_k=2로 줄이면 q2는 놓친다
    assert scripted_report().context_hit_rate == pytest.approx(2 / 3)
    narrow = scripted_report(config=TutorConfig(top_k=2))
    assert narrow.context_hit_rate == pytest.approx(1 / 3)
    assert [r.case.id for r in narrow.misses()] == ["q2", "q3"]


def test_min_score_filters_what_reaches_the_model():
    rep = scripted_report(config=TutorConfig(min_score=0.65))
    assert rep.context_hit_rate == pytest.approx(1 / 3)  # q2 정답(0.6)이 하한 밑
    assert rep.negative_rejected == pytest.approx(1.0)  # 0.3, 0.55는 거름, 결과 없음도 거름
    assert rep.rejected_by_kind == {"not_found": 1.0, "unit_locked": 1.0}
    assert rep.false_accepts() == []


def test_negative_without_any_filter_reach_the_model():
    rep = scripted_report()
    assert rep.negative_rejected == pytest.approx(1 / 3)  # 결과가 아예 없는 n2만 거른다
    assert [r.case.id for r in rep.false_accepts()] == ["n1", "l1"]


def test_context_token_budget_can_cut_the_gold_text():
    long = chunk("d1", "u1", "앞부분 " * 30 + "정답문장", score=0.9)
    case = answerable("q", "q?", "정답문장")
    full = evaluate_retrieval([case], ScriptedRetriever({"q?": [long]}), course_id=COURSE)
    cut = evaluate_retrieval(
        [case], ScriptedRetriever({"q?": [long]}), course_id=COURSE, config=TutorConfig(context_token_budget=40),
    )
    assert full.context_hit_rate == 1.0 and cut.context_hit_rate == 0.0
    assert cut.hit_at[1] == 1.0  # 순위로는 찾았으나 모델에는 잘려서 전달됐다


def test_scope_leak_is_counted_even_when_answer_is_right():
    case = answerable("q", "q?", "정답")
    leaky = ScriptedRetriever({"q?": [chunk("d1", "u1", "정답", score=0.9), chunk("d2", "u9", "남의 단원", no=2, score=0.4)]})
    rep = evaluate_retrieval([case], leaky, course_id=COURSE)
    assert rep.scope_leaks == 1 and rep.hit_at[1] == 1.0


def test_sweep_trades_kept_answerables_against_rejected_negatives():
    rep = scripted_report()
    point = {p.threshold: p for p in rep.sweep}
    # 정답 청크 점수: q1 0.9, q2 0.6, q3 없음. 부정 최고점: n1 0.3, n2 없음, l1 0.55
    assert (point[0.0].answerable_kept, point[0.0].negative_rejected) == (pytest.approx(2 / 3), pytest.approx(1 / 3))
    assert (point[0.55].answerable_kept, point[0.55].negative_rejected) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert (point[0.6].answerable_kept, point[0.6].negative_rejected) == (pytest.approx(2 / 3), pytest.approx(1.0))
    assert (point[0.65].answerable_kept, point[0.65].negative_rejected) == (pytest.approx(1 / 3), 1.0)
    assert point[0.95].answerable_kept == 0.0


def test_sweep_agrees_with_actual_filtering():
    # 표의 값과 같은 하한으로 실제 튜터 선택을 돌렸을 때 결과가 같아야 한다
    for t in (0.35, 0.6, 0.85):
        rep = scripted_report(config=TutorConfig(min_score=t), thresholds=[t])
        assert rep.sweep[0].negative_rejected == pytest.approx(rep.negative_rejected)
        assert rep.sweep[0].answerable_kept >= rep.context_hit_rate - 1e-9


def test_empty_denominators_are_not_available_not_zero():
    only_negative = evaluate_retrieval(
        [EvalCase("n", "not_found", "q", ("u1",))], ScriptedRetriever({}), course_id=COURSE,
    )
    assert only_negative.hit_at == {1: None, 3: None, 5: None} and only_negative.mrr is None
    assert only_negative.context_hit_rate is None and only_negative.negative_rejected == 1.0
    assert pct(None) == "N/A"
    empty = evaluate_retrieval([], ScriptedRetriever({}), course_id=COURSE)
    assert empty.negative_rejected is None and empty.scope_leaks == 0


def test_ties_are_ranked_by_retriever_order():
    a, b = chunk("d1", "u1", "정답", no=1, score=0.5), chunk("d1", "u1", "다른 말", no=2, score=0.5)
    rep = evaluate_retrieval([answerable("q", "q?", "정답")], ScriptedRetriever({"q?": [a, b]}), course_id=COURSE)
    assert rep.results[0].hit_ranks == (1,)


# ---------- 실험 ----------


def sample():
    return load_cases(SAMPLE / "cases.jsonl"), load_documents(SAMPLE / "corpus")


def test_experiment_on_sample_has_no_scope_leak_and_finds_answers():
    cases, docs = sample()
    result = run_experiment(Experiment("base"), docs, cases, course_id=COURSE)
    assert result.report.scope_leaks == 0
    assert result.report.hit_at[5] == 1.0  # 단어가 겹치게 쓴 문제는 기준선도 찾는다
    assert result.chunk_count == len(build_index(docs, course_id=COURSE, chunking=ChunkingConfig(),
                                                 embedder=Experiment("x").embedder))


def test_chunking_setting_changes_index_and_scores_are_comparable():
    cases, docs = sample()
    results = run_experiments(chunking_grid(["heading", "fixed"], [150, 600]), docs, cases, course_id=COURSE)
    assert [r.experiment.name for r in results] == ["heading-150", "heading-600", "fixed-150", "fixed-600"]
    assert len({r.chunk_count for r in results}) > 1
    assert all(r.report.scope_leaks == 0 for r in results)
    table = comparison_table(results)
    assert table.count("\n") == 5 and "hit@1" in table and "heading-150" in table


def test_experiment_names_must_be_unique():
    cases, docs = sample()
    with pytest.raises(ValueError, match="unique"):
        run_experiments([Experiment("a"), Experiment("a")], docs, cases, course_id=COURSE)


def test_experiment_applies_tutor_settings():
    cases, docs = sample()
    loose = run_experiment(Experiment("loose"), docs, cases, course_id=COURSE).report
    strict = run_experiment(Experiment("strict", tutor=TutorConfig(min_score=0.5)), docs, cases, course_id=COURSE).report
    assert strict.negative_rejected > loose.negative_rejected and strict.context_hit_rate < loose.context_hit_rate


def test_index_does_not_drop_low_scores_before_the_tutor_does():
    # 인덱스가 먼저 거르면 min_score 표(sweep)의 낮은 하한 구간이 실제와 달라진다
    _, docs = sample()
    index = build_index(docs, course_id=COURSE, chunking=ChunkingConfig(strategy="heading"),
                        embedder=Experiment("x").embedder)
    found = index.search(query="오늘 서울 날씨 알려줘", course_id=COURSE, unit_ids=["u1", "u2"])
    assert any(c["score"] == 0.0 for c in found)  # 점수 0인 청크도 후보에 남아 있다


def test_report_helpers_render_without_error():
    cases, docs = sample()
    rep = run_experiment(Experiment("base", chunking=ChunkingConfig(strategy="heading")), docs, cases,
                         course_id=COURSE).report
    assert sweep_table(rep, step=5).splitlines()[0].startswith("| min_score")
    assert any("n01" in line for line in failure_lines(rep))  # 기본 min_score=0.0은 아무것도 거르지 않는다


# ---------- 종단 평가 ----------


def make_deps(corpus, llm=None, config=None):
    def hooks_factory(ctx):
        return HarnessHooks(
            ctx, RuleSnapshot({v.rule_id: v for v in INITIAL_RULE_VERSIONS}), daily_usage=DailyUsage(1_000, 50_000),
            tool_policies=(SEARCH_TOOL_POLICY,), semantic_checker=lambda text: SemanticVerdict(True),
            clock=lambda: datetime(2026, 12, 19, tzinfo=UTC),
        )

    return TutorDeps(FakeRetriever(corpus), llm or FakeLLM(), hooks_factory, config or TutorConfig())


E2E_CORPUS = [
    chunk("doc-s3", "u1", "S3는 객체 스토리지 서비스이며 객체 하나의 최대 크기는 5TB이다.", score=0.0),
    chunk("doc-rds", "u3", "다중 AZ는 장애 시 대기 인스턴스로 전환한다.", score=0.0),
]
E2E_CASES = [
    EvalCase("a1", "answerable", "S3 객체 스토리지 최대 크기", ("u1",), (GoldPassage("doc-s3", "최대 크기는 5TB이다"),), ("5TB", "객체")),
    EvalCase("n1", "not_found", "오늘 서울 날씨 알려줘", ("u1",)),
    EvalCase("l1", "unit_locked", "다중 AZ 장애 시 대기 인스턴스 전환", ("u1",), (GoldPassage("doc-rds", "대기 인스턴스로 전환한다"),)),
]


def test_end_to_end_report_counts_status_citation_keywords_and_usage():
    llm = FakeLLM(answer="객체 하나의 최대 크기는 5TB입니다.", usage=(300, 100))
    rep = evaluate_tutor(E2E_CASES, make_deps(E2E_CORPUS, llm), course_id="saa")
    assert rep.n == 3 and rep.status_accuracy == 1.0 and rep.errors == 0
    assert rep.citation_hit_rate == 1.0 and rep.keyword_recall == 1.0
    assert rep.wrong_answer_rate == 0.0 and rep.false_block_rate == 0.0
    assert len(llm.calls) == 1  # 근거가 없는 두 문제는 모델을 부르지 않는다
    assert rep.mean_input_tokens == pytest.approx(100.0) and rep.mean_output_tokens == pytest.approx(100 / 3)
    assert rep.wrong() == [] and rep.p95_seconds is not None


def test_end_to_end_each_case_starts_a_fresh_conversation():
    seen = []
    deps = make_deps(E2E_CORPUS)
    original = deps.hooks_factory

    def spy(ctx):
        seen.append((ctx.request_id, ctx.thread_id))
        return original(ctx)

    evaluate_tutor(E2E_CASES, replace(deps, hooks_factory=spy), course_id="saa")
    assert [s[1] for s in seen] == ["eval-a1", "eval-n1", "eval-l1"] and len({s[0] for s in seen}) == 3


def test_end_to_end_flags_wrong_answers_and_bad_citation():
    llm = FakeLLM(answer="모르겠습니다.", cite="invalid")
    rep = evaluate_tutor(E2E_CASES, make_deps(E2E_CORPUS, llm), course_id="saa")
    assert rep.status_accuracy == pytest.approx(2 / 3)  # 인용이 무효면 근거 없음 처리 → a1이 not_found
    assert [r.case.id for r in rep.wrong()] == ["a1"] and rep.citation_hit_rate is None


def test_end_to_end_answer_to_unanswerable_is_counted_as_wrong_answer():
    corpus = [chunk("doc-x", "u1", "서울 날씨 정보는 기상청이 제공한다.")]
    rep = evaluate_tutor([E2E_CASES[1]], make_deps(corpus), course_id="saa")
    assert rep.wrong_answer_rate == 1.0 and rep.status_accuracy == 0.0


def test_end_to_end_citing_the_wrong_chunk_misses_the_gold():
    corpus = [chunk("doc-s3", "u1", "S3 버킷 이름은 전역에서 고유해야 한다. 객체 스토리지 최대 크기와는 무관한 문장.", no=1),
              chunk("doc-s3", "u1", "객체 하나의 최대 크기는 5TB이다.", no=2)]
    deps = make_deps(corpus, FakeLLM(cite="all"))
    # 두 청크를 모두 인용하면 정답 청크가 포함되어 적중이다
    assert evaluate_tutor([E2E_CASES[0]], deps, course_id="saa").citation_hit_rate == 1.0
    only_wrong = [corpus[0]]
    rep = evaluate_tutor([E2E_CASES[0]], make_deps(only_wrong), course_id="saa")
    assert rep.status_accuracy == 1.0 and rep.citation_hit_rate == 0.0  # 답은 했지만 근거가 틀렸다


def test_end_to_end_model_error_is_recorded_and_run_continues():
    llm = FakeLLM(error=TutorModelError("upstream 503"))
    rep = evaluate_tutor(E2E_CASES, make_deps(E2E_CORPUS, llm), course_id="saa")
    assert rep.errors == 1 and rep.results[0].status == "error" and "503" in rep.results[0].error
    assert [r.status for r in rep.results[1:]] == ["not_found", "not_found"]
    assert rep.status_accuracy == pytest.approx(2 / 3)


# ---------- CLI ----------


def run_cli(*args):
    return cli.main(["--cases", str(SAMPLE / "cases.jsonl"), "--corpus", str(SAMPLE / "corpus"), *args])


def test_cli_prints_table_and_succeeds(capsys):
    assert run_cli("--strategy", "heading", "fixed", "--max-chars", "300", "--details") == 0
    out = capsys.readouterr().out
    assert "heading-300" in out and "fixed-300" in out and "min_score" in out and "실패 문제" in out


def test_cli_stops_on_label_errors(tmp_path, capsys):
    bad = tmp_path / "c.jsonl"
    bad.write_text(json.dumps({"id": "a", "kind": "answerable", "question": "q", "allowed_unit_ids": ["u1"],
                               "gold": [{"doc_id": "doc-s3", "quote": "없는 문장"}]}) + "\n", encoding="utf-8")
    assert cli.main(["--cases", str(bad), "--corpus", str(SAMPLE / "corpus")]) == 2
    assert "평가를 중단" in capsys.readouterr().err


def test_cli_reports_unreadable_input(tmp_path, capsys):
    assert cli.main(["--cases", str(tmp_path / "missing.jsonl"), "--corpus", str(SAMPLE / "corpus")]) == 2
    assert "입력 오류" in capsys.readouterr().err


def test_issue_comment_has_conditions_and_ids_but_no_question_text(capsys):
    assert run_cli("--strategy", "heading", "fixed", "--max-chars", "300", "--issue-comment") == 0
    out = capsys.readouterr().out
    assert "데이터 해시" in out and "코드 커밋" in out and "heading-300" in out and "실패한 문제 ID" in out
    assert "--issue-comment" not in out  # 명령에서 이 옵션은 뺀다(같은 명령을 다시 돌리면 일반 출력이 나오게)
    cases, _ = sample()
    assert not any(c.question in out for c in cases) and not any(g.quote in out for c in cases for g in c.gold)


def test_dataset_hash_changes_when_a_case_or_document_changes(tmp_path):
    from app.ai.eval.report import dataset_hash

    cases, corpus = tmp_path / "c.jsonl", tmp_path / "corpus"
    corpus.mkdir()
    cases.write_text("a", encoding="utf-8")
    (corpus / "d.md").write_text("x", encoding="utf-8")
    base = dataset_hash(cases, corpus)
    assert base == dataset_hash(cases, corpus)
    cases.write_text("b", encoding="utf-8")
    assert dataset_hash(cases, corpus) != base
    cases.write_text("a", encoding="utf-8")
    (corpus / "d.md").write_text("y", encoding="utf-8")
    assert dataset_hash(cases, corpus) != base


def test_git_revision_flags_uncommitted_code_including_new_files(tmp_path, monkeypatch):
    import subprocess

    from app.ai.eval.report import git_revision

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "a.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "app")
    git("commit", "-qm", "init")
    monkeypatch.chdir(tmp_path)
    clean = git_revision()
    assert "변경" not in clean
    (tmp_path / "notes.txt").write_text("코드가 아닌 파일", encoding="utf-8")
    assert git_revision() == clean
    (tmp_path / "app" / "new.py").write_text("y = 2\n", encoding="utf-8")
    assert "커밋되지 않은 변경" in git_revision()


def test_grid_combines_overlap_budget_and_top_k_with_distinct_names():
    experiments = chunking_grid(["fixed"], [100, 200], overlaps=["0", "10%"], budgets=[500, 900], top_ks=[2, 4])
    assert len(experiments) == 16 and len({e.name for e in experiments}) == 16
    last = experiments[-1]
    assert last.name == "fixed-200-ov20-b900-k4"
    assert (last.chunking.overlap_chars, last.tutor.context_token_budget, last.tutor.top_k) == (20, 900, 4)


def test_grid_keeps_short_names_when_nothing_else_varies():
    assert [e.name for e in chunking_grid(["fixed"], [300])] == ["fixed-300"]


def test_shared_index_gives_the_same_result_as_a_separate_run():
    cases, docs = sample()
    grid = chunking_grid(["fixed"], [60], budgets=[30, 500])
    together = run_experiments(grid, docs, cases, course_id=COURSE)
    apart = [run_experiment(e, docs, cases, course_id=COURSE) for e in grid]
    assert [(r.chunk_count, r.report.context_hit_rate) for r in together] == [
        (r.chunk_count, r.report.context_hit_rate) for r in apart]


def test_cli_accepts_overlap_and_context_budget(capsys):
    assert run_cli("--max-chars", "100", "--overlap", "0%", "10%", "--context-budget", "200", "600") == 0
    out = capsys.readouterr().out
    assert "fixed-100-ov10-b600" in out and "근거 토큰 예산=200, 600" in out


def test_cli_rejects_bad_overlap_and_budget(capsys):
    assert run_cli("--max-chars", "100", "--overlap", "90%") == 2
    assert run_cli("--context-budget", "0") == 2
