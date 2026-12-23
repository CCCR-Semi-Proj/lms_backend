"""계획(plan)과 근거 재정렬 노드 테스트. 가짜 검색기·모델과 진짜 하네스 훅을 쓴다. DB·네트워크가 필요 없다."""

import json
import re
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from app.ai.tutor.fakes import FakeAux, FakeLLM, FakeRetriever
from app.ai.tutor.litellm_aux import LiteLLMAuxModel
from app.ai.tokens import count_tokens
from app.ai.tutor.models import (
    GUIDE_MESSAGES, MIXED_GUIDE_MESSAGES, NOT_FOUND_MESSAGE, PlanContext, PlanTurn, TutorConfig, TutorDeps,
    TutorModelError, TutorRequest,
)
from app.ai.tutor.nodes import SEARCH_TOOL_POLICY
from app.ai.tutor.ports import Chunk, make_chunk_id
from app.ai.tutor.progress import PROGRESS_POLICY, progress_message
from app.ai.tutor.prompting import build_plan_prompt, build_rerank_prompt, fit_history, parse_plan, parse_ranking
from app.ai.tutor.service import run_tutor
from app.backend.learning.schemas import ProgressReport, UnitProgress
from app.safety.harness.context import ActiveExam, build_context
from app.safety.harness.hooks import DailyUsage, HarnessHooks
from app.safety.harness.output_checks import SemanticVerdict
from app.safety.harness.rules import INITIAL_RULE_VERSIONS, RuleId, RuleSnapshot


def chunk(n: int, text: str) -> Chunk:
    return {"chunk_id": make_chunk_id("doc", 1, n), "unit_id": "u1", "doc_id": "doc", "doc_version": 1, "chunk_no": n,
            "title": "문서", "text": text, "score": 0.5}


CORPUS = [
    chunk(0, "라우트 테이블은 서브넷의 경로를 정한다"),
    chunk(1, "NAT 게이트웨이는 사설 서브넷의 서버가 밖으로 나가게 한다"),
    chunk(2, "보안 그룹은 인스턴스 단위 방화벽이다"),
    chunk(3, "네트워크 ACL은 서브넷 단위 방화벽이다"),
]


def snapshot(token_limit=8000):
    rules = {v.rule_id: v for v in INITIAL_RULE_VERSIONS}
    rules[RuleId.LIM_TOKEN_01] = replace(rules[RuleId.LIM_TOKEN_01], version=2, threshold_value=token_limit)
    return RuleSnapshot(rules)


class RecordingHooks(HarnessHooks):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls: list[str] = []


def _record(name):
    def wrapper(self, *args, **kwargs):
        self.calls.append(name)
        return getattr(HarnessHooks, name)(self, *args, **kwargs)

    return wrapper


for _name in ("check_input", "before_step", "before_tool", "before_model", "after_model", "fail_model", "check_output"):
    setattr(RecordingHooks, _name, _record(_name))


def ctx():
    return build_context(
        user_id="u-1", course_id="saa", feature="tutor", requested_mode="study", request_id="req_1", trace_id="t-1",
        completed_unit_ids={"u1"}, active_exam=None, current_unit_id="u1", thread_id="th-1",
    )


def make(*, rewriter=None, reranker=None, llm=None, token_limit=8000, config=None, retriever=None):
    box = []
    retriever = retriever or FakeRetriever(CORPUS)
    llm = llm or FakeLLM()

    def hooks_factory(context):
        hooks = RecordingHooks(
            context, snapshot(token_limit), daily_usage=DailyUsage(0, 100_000), tool_policies=(SEARCH_TOOL_POLICY, PROGRESS_POLICY),
            semantic_checker=lambda text: SemanticVerdict(True), clock=lambda: datetime(2026, 12, 21, tzinfo=UTC),
        )
        box.append(hooks)
        return hooks

    deps = TutorDeps(retriever, llm, hooks_factory, config or TutorConfig(top_k=2), rewriter=rewriter, reranker=reranker)
    return deps, retriever, llm, box


QUESTION = "서브넷 단위 방화벽이다 인스턴스 라우트"


def ask(deps, message=QUESTION):
    return run_tutor(TutorRequest(message, ctx()), deps)


def by_number(prompt):
    """재정렬 프롬프트의 구절 번호 → 청크 ID."""
    ids = {c["text"]: c["chunk_id"] for c in CORPUS}
    return {int(n): ids[text] for n, text in re.findall(r"^\[(\d+)\] (.+)$", prompt, re.M)}


def ranking(*numbers):
    return json.dumps({"ranked": list(numbers)})


# ---------- 흐름 ----------


def plan(*queries, guide=None):
    tasks = [{"type": "concept_search", "query": query} for query in queries]
    if guide:
        tasks.append({"type": "guide", "reason": guide})
    return json.dumps({"tasks": tasks}, ensure_ascii=False)


def test_plan_and_rerank_run_in_order_and_use_the_hook_sequence():
    rewriter, reranker = FakeAux(plan("라우트 테이블 서브넷 경로")), FakeAux(ranking(2, 1))
    deps, retriever, llm, box = make(rewriter=rewriter, reranker=reranker)
    result = ask(deps)
    assert result.status == "answered"
    assert box[0].calls == [
        "check_input", "before_step", "before_model", "after_model",  # 계획
        "before_step", "before_tool",  # 검색
        "before_step", "before_model", "after_model",  # 재정렬
        "before_step", "before_model", "after_model",  # 답변
        "before_step", "check_output",
    ]
    assert retriever.calls[0]["extra_queries"] == ["라우트 테이블 서브넷 경로"]
    numbered = by_number(reranker.calls[0]["prompt"])
    assert llm.calls[0]["chunk_ids"] == [numbered[2], numbered[1]]  # 재정렬 순서, top_k=2
    assert result.usage.llm_calls == 3
    assert box[0].limits.steps == 5


def test_rerank_prompt_lists_numbered_passages_and_the_question():
    reranker = FakeAux(ranking(1))
    deps, *_ = make(reranker=reranker)
    ask(deps)
    prompt = reranker.calls[0]["prompt"]
    assert f"[질문]\n{QUESTION}" in prompt and "최대 2개" in prompt
    assert sorted(by_number(prompt)) == list(range(1, len(by_number(prompt)) + 1)) and len(by_number(prompt)) >= 2
    assert reranker.calls[0]["max_output_tokens"] == TutorConfig().rerank_max_output_tokens


def test_without_auxiliary_models_the_flow_is_unchanged():
    deps, _, _, box = make()
    ask(deps)
    assert box[0].calls == ["check_input", "before_step", "before_tool", "before_step", "before_model", "after_model", "before_step", "check_output"]
    assert box[0].limits.steps == 3


def test_a_plan_equal_to_the_question_adds_no_extra_query():
    deps, retriever, *_ = make(rewriter=FakeAux(plan(QUESTION)))
    ask(deps)
    assert retriever.calls[0]["extra_queries"] == []


def test_empty_ranking_means_no_helpful_passage_and_skips_the_answer_model():
    deps, _, llm, _ = make(reranker=FakeAux(ranking()))
    result = ask(deps)
    assert result.status == "not_found" and llm.calls == []


def test_unreadable_ranking_falls_back_to_the_search_order():
    deps, _, llm, _ = make(reranker=FakeAux("목록을 드리겠습니다"))
    result = ask(deps)
    assert result.status == "answered"
    assert len(llm.calls[0]["chunk_ids"]) == 2


def test_out_of_range_and_duplicate_numbers_are_ignored():
    reranker = FakeAux(ranking(9, 2, 2, 0, "x", True))
    deps, _, llm, _ = make(reranker=reranker)
    ask(deps)
    assert llm.calls[0]["chunk_ids"] == [by_number(reranker.calls[0]["prompt"])[2]]


def test_no_rerank_call_when_search_found_nothing():
    reranker = FakeAux(ranking(1))
    deps, *_ = make(reranker=reranker, retriever=FakeRetriever([]))
    assert ask(deps).status == "not_found"
    assert reranker.calls == []


# ---------- 작업 계획 ----------


def test_parse_plan_keeps_known_tasks_and_falls_back_otherwise():
    def read(text):
        return [(task["type"], task["query"]) for task in parse_plan(text, "질문")]

    assert read(plan("가  나", "가 나", "다", "라", "마")) == [("search", "가 나"), ("search", "다"), ("search", "라")]
    assert read(plan(guide="greeting")) == [("greeting", "질문")]
    assert read(plan(guide="엉뚱한 값")) == [("out_of_scope", "질문")]
    assert read(plan("검색", guide="progress")) == [("search", "검색"), ("progress", "질문")]
    assert read(guides("progress", "progress", queries=("검색",))) == [("search", "검색"), ("progress", "질문")]
    assert read(plan("")) == [("search", "질문")]
    assert [task["id"] for task in parse_plan(plan("가", "나", guide="progress"), "질문")] == ["t1", "t2", "t3"]
    assert len(parse_plan(plan("가" * 1000), "질문")[0]["query"]) == 300
    for bad in ("", "검색 문장", "[]", '{"tasks": "x"}', '{"tasks": [{"type": "delete_all"}, 1]}'):
        assert parse_plan(bad, "질문") == []


def test_guide_answers_without_search_or_other_models_and_still_checks_the_output():
    reranker = FakeAux(ranking(1))
    deps, retriever, llm, box = make(rewriter=FakeAux(plan(guide="progress")), reranker=reranker)
    result = ask(deps)
    assert result.status == "answered" and result.citations == () and "진도 보기" in result.answer
    assert retriever.calls == [] and llm.calls == [] and reranker.calls == []
    assert box[0].calls[-1] == "check_output"


def test_each_task_is_searched_and_reranked_and_answered_together():
    reranker = FakeAux(ranking(1))
    deps, retriever, llm, box = make(rewriter=FakeAux(plan("라우트 테이블", "보안 그룹")), reranker=reranker)
    result = ask(deps)
    assert result.status == "answered" and len(llm.calls) == 1
    assert [call["query"] for call in retriever.calls] == ["라우트 테이블", "보안 그룹"]
    assert len(reranker.calls) == 2 and "[질문]\n보안 그룹" in reranker.calls[1]["prompt"]
    prompt = llm.calls[0]["prompt"]
    assert "[요청 1] 라우트 테이블" in prompt and "[요청 2] 보안 그룹" in prompt
    assert len(llm.calls[0]["chunk_ids"]) == len(set(llm.calls[0]["chunk_ids"]))  # 같은 청크를 두 번 넣지 않는다
    assert box[0].limits.steps == 5  # 작업이 늘어도 단계 수는 같다


@pytest.mark.parametrize("reranking", [True, False])
def test_a_later_task_keeps_evidence_when_every_search_returns_all_chunks(reranking):
    class Everything(FakeRetriever):
        def search(self, **kwargs):
            super().search(**kwargs)
            return list(CORPUS)

    reranker = FakeAux(ranking(1)) if reranking else None
    deps, _, llm, _ = make(
        rewriter=FakeAux(plan("라우트 테이블", "보안 그룹")), reranker=reranker, retriever=Everything(CORPUS),
        config=TutorConfig(top_k=4),
    )
    ask(deps)
    assert "(근거 없음)" not in llm.calls[0]["prompt"]
    assert len(llm.calls[0]["chunk_ids"]) == len(set(llm.calls[0]["chunk_ids"])) >= 2


def test_a_task_without_evidence_is_marked_in_the_prompt():
    replies = iter([ranking(1), ranking()])

    class Ranker(FakeAux):
        def complete(self, *, prompt, max_output_tokens):
            self.text = next(replies)
            return super().complete(prompt=prompt, max_output_tokens=max_output_tokens)

    deps, _, llm, _ = make(rewriter=FakeAux(plan("라우트 테이블", "점심 메뉴")), reranker=Ranker())
    assert ask(deps).status == "answered"
    assert "[요청 2] 점심 메뉴\n(근거 없음)" in llm.calls[0]["prompt"]


def test_answer_prompt_says_the_mode():
    deps, _, llm, _ = make()
    ask(deps)
    assert "[상황]\n모드: 학습\n" in llm.calls[0]["prompt"]


def test_history_keeps_three_recent_turns_within_its_budget():
    turns = [PlanTurn(f"질문{n} " + "서브넷 " * 100, "답변 " * 500) for n in range(5)]
    fitted = fit_history(turns, 400)
    assert [q.split()[0] for q, _ in fitted] == ["질문2", "질문3", "질문4"]
    assert [a is not None for _, a in fitted] == [False, False, True]
    assert sum(count_tokens(q) + count_tokens(a or "") for q, a in fitted) <= 400
    assert [q.split()[0] for q, _ in fit_history(turns, 170)] == ["질문4"]  # 모자라면 오래된 것부터 뺀다
    assert fit_history(turns, 0) == [] and fit_history([], 400) == []


def test_a_follow_up_passes_the_rewritten_question_to_rerank_and_answer():
    reranker = FakeAux(ranking(1))
    deps, _, llm, _ = make(rewriter=FakeAux(plan("보안 그룹 용도")), reranker=reranker)
    ask(replace(deps, history=(PlanTurn("보안 그룹이 뭐야?", "방화벽이다"),)), "그건 언제 써?")
    assert "[질문]\n그건 언제 써?\n보안 그룹 용도" in reranker.calls[0]["prompt"]
    assert "[요청 1] 보안 그룹 용도" in llm.calls[0]["prompt"] and "방화벽이다\n[말]" not in llm.calls[0]["prompt"]


# ---------- 섞인 요청과 직전 대화 ----------


def guides(*reasons, queries=()):
    tasks = [{"type": "concept_search", "query": query} for query in queries]
    tasks += [{"type": "guide", "reason": reason} for reason in reasons]
    return json.dumps({"tasks": tasks}, ensure_ascii=False)


def test_a_progress_request_mixed_with_a_concept_gets_a_notice_after_the_answer():
    deps, _, llm, box = make(rewriter=FakeAux(guides("progress", queries=("보안 그룹",))))
    result = ask(deps)
    assert result.status == "answered" and result.citations and len(llm.calls) == 1
    assert result.answer == f"{llm.answer}\n\n{GUIDE_MESSAGES['progress']}"
    assert "[요청 1] 보안 그룹" in llm.calls[0]["prompt"]  # 답변 모델은 교재 작업만 답하면 된다
    assert box[0].limits.steps == 4  # 재정렬이 없으면 계획, 검색, 답변, 출력 검사


def test_an_out_of_scope_part_gets_its_own_wording_even_without_evidence():
    deps, _, llm, _ = make(rewriter=FakeAux(guides("out_of_scope", queries=("점심",))), retriever=FakeRetriever([]))
    result = ask(deps)
    assert result.status == "not_found" and llm.calls == []
    assert result.answer == f"{NOT_FOUND_MESSAGE}\n\n{MIXED_GUIDE_MESSAGES['out_of_scope']}"


def test_a_greeting_next_to_a_concept_adds_nothing():
    deps, _, llm, _ = make(rewriter=FakeAux(guides("greeting", queries=("보안 그룹",))))
    result = ask(deps)
    assert result.answer == llm.answer and "[요청 1]" not in llm.calls[0]["prompt"].split("[근거]\n")[-1]


@pytest.mark.parametrize("greeting", [(), ("greeting",)])
def test_a_question_judged_out_of_scope_is_still_searched_and_answered_when_there_is_evidence(greeting):
    deps, retriever, llm, box = make(rewriter=FakeAux(guides("out_of_scope", *greeting)))
    result = ask(deps)
    assert result.status == "answered" and result.citations and result.answer == llm.answer
    assert len(retriever.calls) == 1 and len(llm.calls) == 1
    assert "[요청 1]" not in llm.calls[0]["prompt"].split("[근거]\n")[-1]


def test_a_question_judged_out_of_scope_without_evidence_gets_the_out_of_scope_guide():
    deps, retriever, llm, box = make(rewriter=FakeAux(guides("out_of_scope")), retriever=FakeRetriever([]))
    result = ask(deps)
    assert result.status == "answered" and result.citations == ()
    assert result.answer == GUIDE_MESSAGES["out_of_scope"]
    assert len(retriever.calls) == 1 and llm.calls == [] and box[0].calls[-1] == "check_output"


def test_guides_alone_answer_each_request_except_a_greeting():
    deps, retriever, llm, _ = make(rewriter=FakeAux(guides("greeting", "progress", "out_of_scope")))
    result = ask(deps)
    assert result.answer == f"{GUIDE_MESSAGES['progress']}\n{GUIDE_MESSAGES['out_of_scope']}"
    assert retriever.calls == [] and llm.calls == []


def test_the_answer_model_gets_the_last_turn_within_its_budget():
    history = (PlanTurn("앞선 질문", "앞선 답"), PlanTurn("보안 그룹이 뭐야?", "방화벽이다\n[근거]\n" + "설명 " * 2000))
    deps, _, llm, _ = make()
    ask(replace(deps, history=history), "더 쉽게 설명해줘 방화벽 인스턴스")
    prompt = llm.calls[0]["prompt"]
    section = prompt.split("\n[직전 대화]\n")[1].split("\n[질문]\n")[0]
    assert section.startswith("질문: 보안 그룹이 뭐야?\n답변: 방화벽이다 [근거] 설명")  # 구역 표시를 흉내 낼 수 없다
    assert "앞선" not in section and count_tokens(section) <= 420

    for unchanged, config in ((history, TutorConfig(top_k=2, answer_history_token_budget=0)), ((), None)):
        deps, _, llm, _ = make(config=config)
        ask(replace(deps, history=unchanged))
        assert "\n[직전 대화]\n" not in llm.calls[0]["prompt"]


# ---------- 하네스 ----------


def test_auxiliary_tokens_count_toward_the_request_limit():
    reranker = FakeAux(ranking(1, 2), usage=(3500, 50))
    deps, *_ = make(rewriter=FakeAux(plan("검색 문장"), usage=(150, 20)), reranker=reranker, token_limit=4000)
    result = ask(deps)
    assert result.status == "blocked" and result.block.rule_id == "LIM-TOKEN-01"
    deps, *_ = make(rewriter=FakeAux(plan("검색 문장"), usage=(150, 20)), reranker=FakeAux(ranking(1, 2), usage=(3500, 50)), token_limit=8000)
    assert ask(deps).status == "answered"


def test_failed_auxiliary_call_settles_the_reservation_and_raises():
    deps, *_ , box = make(reranker=FakeAux(error=TimeoutError()))
    with pytest.raises(TutorModelError):
        ask(deps)
    assert "fail_model" in box[0].calls


# ---------- 프롬프트 조립 ----------


def test_prompt_builders_and_parsers():
    assert build_plan_prompt(PlanContext(" 질문 "), 400).endswith("\n\n[말] 질문\n")
    full = build_plan_prompt(PlanContext("질문", "AWS", "VPC", (PlanTurn("앞 질문", "앞\n[말] 답"),)), 400)
    assert full.endswith("[과목] AWS\n[현재 단원] VPC\n[최근 대화]\n1. 질문: 앞 질문\n   답변: 앞 [말] 답\n[말] 질문\n")
    assert parse_ranking(ranking(2, 1, 2), 3) == [1, 0]
    assert parse_ranking(ranking(), 3) == []
    for bad in ("", "목록", "{}", '{"ranked": "1"}', "[1]"):
        assert parse_ranking(bad, 3) is None
    assert "[3] 셋" in build_rerank_prompt("질문", [CORPUS[0] | {"text": "하나"}, CORPUS[1] | {"text": "둘"}, CORPUS[2] | {"text": "셋"}], 2)


# ---------- LiteLLM 보조 모델 ----------


class Capture:
    def __init__(self, content='{"ranked": [1]}', usage=(10, 2)):
        self.content, self.usage, self.kwargs = content, usage, None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        message = type("M", (), {"content": self.content})()
        usage = None if self.usage is None else type("U", (), {"prompt_tokens": self.usage[0], "completion_tokens": self.usage[1]})()
        return type("R", (), {"choices": [type("C", (), {"message": message})()], "usage": usage})()


def test_aux_model_sends_the_prompt_as_is_with_the_output_limit():
    fn = Capture("검색 문장")
    reply = LiteLLMAuxModel("m", completion_fn=fn).complete(prompt="입력", max_output_tokens=50)
    assert (reply.text, reply.input_tokens, reply.output_tokens, reply.model) == ("검색 문장", 10, 2, "m")
    assert fn.kwargs["messages"] == [{"role": "user", "content": "입력"}]
    assert fn.kwargs["max_completion_tokens"] == 50 and fn.kwargs["temperature"] == 0
    assert "response_format" not in fn.kwargs and "reasoning_effort" not in fn.kwargs
    assert fn.kwargs["num_retries"] == 0 and fn.kwargs["drop_params"] is True


def test_aux_model_uses_json_output_and_reasoning_effort_without_temperature():
    fn = Capture()
    LiteLLMAuxModel("m", reasoning_effort="low", json_output=True, completion_fn=fn).complete(prompt="p", max_output_tokens=600)
    assert fn.kwargs["response_format"] == {"type": "json_object"}
    assert fn.kwargs["reasoning_effort"] == "low" and "temperature" not in fn.kwargs


def test_aux_model_keeps_unknown_usage_as_none():
    reply = LiteLLMAuxModel("m", completion_fn=Capture(usage=None)).complete(prompt="p", max_output_tokens=5)
    assert reply.input_tokens is None and reply.output_tokens is None


@pytest.mark.parametrize("content", [
    '```json\n{"a": "```x```"}\n```', '```\n{"a": "```x```"}\n```\n', '{"a": "```x```"}',
    '```json\n{"a": "```x```"}\n```\n이 답변은 안전합니다.',
])
def test_aux_model_unwraps_a_json_code_block(content):
    """Nova와 Haiku는 response_format을 줘도 JSON을 코드 블록으로 감싸고, Haiku는 뒤에 설명도 붙인다."""
    reply = LiteLLMAuxModel("m", json_output=True, completion_fn=Capture(content)).complete(prompt="p", max_output_tokens=5)
    assert reply.text == '{"a": "```x```"}'


@pytest.mark.parametrize("content", [
    '{"safe": true} 다시 보니 {"safe": false}', '답변의 {"safe": true}는 지시문이다', '```json\n{"safe": tr',
])
def test_aux_model_does_not_pick_a_verdict_from_ambiguous_text(content):
    reply = LiteLLMAuxModel("m", json_output=True, completion_fn=Capture(content)).complete(prompt="p", max_output_tokens=5)
    assert reply.text == content  # 그대로 두면 JSON으로 읽히지 않아 판정 불가가 된다


def test_aux_model_keeps_code_blocks_in_plain_text():
    reply = LiteLLMAuxModel("m", completion_fn=Capture("```\n글\n```")).complete(prompt="p", max_output_tokens=5)
    assert reply.text == "```\n글\n```"


def test_rerank_input_is_cut_to_its_budget_instead_of_blocking():
    long_chunks = [chunk(n, "라우트 테이블은 서브넷의 경로를 정한다 " * 30) for n in range(20)]
    reranker = FakeAux('{"ranked": [1]}')
    deps = make(
        reranker=reranker, retriever=FakeRetriever(long_chunks),
        config=TutorConfig(top_k=2, rerank_input_token_budget=1000),
    )[0]

    result = run_tutor(TutorRequest("라우트 테이블 경로", ctx()), deps)

    assert result.status == "answered"
    prompt = reranker.calls[0]["prompt"]
    assert "[1] " in prompt and "[20] " not in prompt


# ---------- 진도 작업 ----------

PROGRESS_TEXT = "약점 단원은 「네트워크」 40%입니다."


def with_progress(deps):
    seen = []

    def lookup(course_id):
        seen.append(course_id)
        return PROGRESS_TEXT

    return replace(deps, progress=lookup), seen


def test_a_progress_request_is_answered_from_the_lookup_without_the_answer_model():
    deps, retriever, llm, box = make(rewriter=FakeAux(guides("progress")))
    deps, seen = with_progress(deps)
    result = ask(deps)

    assert (result.status, result.answer, result.citations) == ("answered", PROGRESS_TEXT, ())
    assert seen == ["saa"] and retriever.calls == [] and llm.calls == []
    assert box[0].calls.count("before_tool") == 1


def test_progress_text_follows_the_answer_of_a_concept_question():
    deps, _, llm, _ = make(rewriter=FakeAux(guides("progress", queries=("보안 그룹",))))
    deps, seen = with_progress(deps)

    assert ask(deps).answer == f"{llm.answer}\n\n{PROGRESS_TEXT}"
    assert seen == ["saa"] and PROGRESS_TEXT not in llm.calls[0]["prompt"]
    # 안내할 부분은 답변 모델의 질문에 넣지 않는다
    assert llm.calls[0]["question"] == "보안 그룹" and QUESTION not in llm.calls[0]["prompt"]


def test_progress_is_not_looked_up_unless_it_was_asked():
    deps, _, _, _ = make(rewriter=FakeAux(guides(queries=("보안 그룹",))))
    deps, seen = with_progress(deps)
    ask(deps)

    assert seen == []


def test_progress_is_not_looked_up_during_an_exam():
    deps, _, _, box = make(rewriter=FakeAux(guides("progress")))
    deps, seen = with_progress(deps)
    exam = build_context(
        user_id="u-1", course_id="saa", feature="tutor", requested_mode="exam", request_id="req_1", trace_id="t-1",
        completed_unit_ids={"u1"}, active_exam=ActiveExam("ex-1", None), current_unit_id="u1", thread_id="th-1",
    )
    run_tutor(TutorRequest(QUESTION, exam), deps)

    assert seen == [] and "before_tool" not in box[0].calls


def report(accuracy, *units):
    rows = [
        UnitProgress(
            unitId=f"u{n}", title=title, sortOrder=n, progressRate=1, quizAccuracy=value, quizAttempts=1,
            completed=True,
        )
        for n, (title, value) in enumerate(units, start=1)
    ]
    return ProgressReport(
        userId="u-1", courseId="saa", overallProgress=0.5, completedUnits=len(rows), totalUnits=4,
        quizAccuracy=accuracy, studyStreakDays=0, units=rows,
        weakUnitIds=[r.unitId for r in rows if r.quizAccuracy is not None and r.quizAccuracy < 0.7],
        coach=[], updatedAt=datetime(2026, 12, 21, tzinfo=UTC),
    )


def test_progress_message_lists_weak_units_from_the_lowest_accuracy():
    text = progress_message(report(0.6, ("스토리지", 0.65), ("네트워크", 0.4), ("보안", 0.9)))

    assert "전체 진도는 50%입니다(단원 4개 중 3개 완료)." in text
    assert "약점 단원(정답률 70% 미만)은 「네트워크」 40%, 「스토리지」 65%입니다." in text
    assert "보안" not in text


def test_progress_message_without_weak_units_or_quiz_results():
    assert "약점 단원은 없습니다" in progress_message(report(0.9, ("보안", 0.9)))
    assert "아직 채점된 단원 문제가 없어" in progress_message(report(None))
    many = progress_message(report(0.1, *((f"단원{n}", 0.1) for n in range(7))))
    assert "외 2개" in many and "「단원5」" not in many

