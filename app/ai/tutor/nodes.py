"""튜터 그래프의 노드. 하네스 훅은 hooks.py가 정한 순서로만 부른다.

    check_input → (before_step → [before_tool] → before_model → after_model | fail_model)* → check_output

노드마다 요청 하나의 HarnessHooks를 쓰므로 노드는 요청마다 새로 만든다.
"""

import math
from collections.abc import Sequence

from app.ai.tokens import count_tokens, truncate_tokens
from app.ai.tutor.aws_documentation import AWS_DOCUMENTATION_POLICY
from app.ai.tutor.models import (
    GUIDE_MESSAGES, MIXED_GUIDE_MESSAGES, NOT_FOUND_MESSAGE, PlanContext, TutorDeps, TutorModelError,
)
from app.ai.tutor.ports import AuxLLM, AuxReply, Chunk
from app.ai.tutor.prompting import (
    build_plan_prompt, build_rerank_prompt, build_tutor_prompt, fit_last_turn, parse_plan, parse_ranking,
)
from app.ai.tutor.state import CitationDict, TaskResult, TutorState
from app.safety.harness.context import Feature, HarnessContext
from app.safety.harness.hooks import HarnessHooks, ToolPolicy
from app.tracing import span

SEARCH_TOOL_NAME = "course_search"

# 단원 범위 검색 도구의 정책. 이름과 인자는 MCP 연결(A-2) 때 실제 도구에 맞춘다.
# hooks_factory가 tool_policies에 이 정책을 넣어야 검색할 수 있다(등록하지 않으면 하네스가 차단한다).
SEARCH_TOOL_POLICY = ToolPolicy(
    SEARCH_TOOL_NAME,
    features={Feature.TUTOR},
    allowed_args={"query", "course_id", "unit_ids"},
    course_arg="course_id",
    unit_arg="unit_ids",
    allowed_in_exam=True,
)

_EXCERPT_CHARS = 200


def select_context(chunks: Sequence[Chunk], *, top_k: int, min_score: float, token_budget: int) -> list[Chunk]:
    """점수 높은 순으로 top_k개, 토큰 예산 안에서 고른다. 첫 청크가 예산보다 길면 잘라서 쓴다."""
    ranked = sorted((c for c in chunks if c["score"] >= min_score), key=lambda c: c["score"], reverse=True)
    return _take(ranked, top_k, token_budget)


def select_ranked_context(chunks: Sequence[Chunk], *, top_k: int, token_budget: int) -> list[Chunk]:
    """검색기가 정한 순서(벡터와 키워드 순위를 합친 순서)를 바꾸지 않고 top_k개를 토큰 예산 안에서 고른다.

    점수 하한은 검색기가 질문 단위로 적용한다. 청크별 점수로 다시 정렬하거나 거르면 키워드로 찾은 청크가 빠진다.
    """
    return _take(list(chunks), top_k, token_budget)


def _take(ranked: Sequence[Chunk], top_k: int, token_budget: int) -> list[Chunk]:
    picked: list[Chunk] = []
    used = 0
    for chunk in ranked[:top_k]:
        remaining = token_budget - used
        if remaining <= 0:
            break
        size = count_tokens(chunk["text"])
        if size > remaining:
            if picked:
                continue
            chunk = {**chunk, "text": truncate_tokens(chunk["text"], remaining)}
            size = count_tokens(chunk["text"])
        picked.append(chunk)
        used += size
    return picked


def estimate_input_tokens(prompt: str, margin: float) -> int:
    """호출 전 입력 토큰 추정: 보낼 프롬프트를 세고 여유분을 더한다.

    여유분은 API가 메시지에 붙이는 형식 토큰과 모델별 토크나이저 차이를 덮는다. 정산은 실제 사용량으로 한다.
    """
    return math.ceil(count_tokens(prompt) * (1 + margin))


def verify_citations(cited_ids: Sequence[str], provided: Sequence[Chunk]) -> list[Chunk]:
    """모델이 밝힌 인용 중 실제로 제공한 청크만 남긴다(중복 제거, 모델 응답 순서 유지)."""
    by_id = {c["chunk_id"]: c for c in provided}
    seen: set[str] = set()
    verified: list[Chunk] = []
    for chunk_id in cited_ids:
        if chunk_id in by_id and chunk_id not in seen:
            seen.add(chunk_id)
            verified.append(by_id[chunk_id])
    return verified


def _citation(chunk: Chunk) -> CitationDict:
    citation: CitationDict = {
        "chunk_id": chunk["chunk_id"],
        "unit_id": chunk["unit_id"],
        "doc_id": chunk["doc_id"],
        "doc_version": chunk["doc_version"],
        "chunk_no": chunk["chunk_no"],
        "title": chunk["title"],
        "excerpt": chunk["text"][:_EXCERPT_CHARS],  # 모델이 쓴 글이 아니라 검색된 원문
        "score": chunk["score"],
    }
    if "source_url" in chunk:
        citation["source_url"] = chunk["source_url"]
    return citation


def _notices(state: dict) -> list[str]:
    """따로 알려야 하는 안내 이유. 인사는 다른 요청과 함께 오면 덧붙이지 않는다."""
    return [reason for reason in state.get("guides", []) if reason != "greeting"]


def _doubted_out_of_scope(state: dict) -> bool:
    """plan이 범위 밖이라고만 판단한 요청. 판단이 틀릴 수 있어 검색해 보고, 근거가 없을 때 범위 밖 안내를 한다."""
    return not state.get("tasks") and _notices(state) == ["out_of_scope"]


def _results(state: dict, found: dict) -> list[TaskResult]:
    """검색·재정렬 결과를 작업별로 묶는다. 작업이 나뉘지 않았으면 근거 전부가 작업 하나의 것이다."""
    chunks = found.get("chunks", [])
    tasks = state.get("tasks") or [state["safe_message"]]
    groups = found.get("groups")
    if not groups:
        return [{"query": tasks[0], "chunks": chunks}]
    by_id = {c["chunk_id"]: c for c in chunks}
    return [
        {"query": query, "chunks": [by_id[i] for i in group if i in by_id]}
        for query, group in zip(tasks, groups, strict=True)
    ]


class TutorNodes:
    def __init__(self, deps: TutorDeps, hooks: HarnessHooks, ctx: HarnessContext) -> None:
        self._deps = deps
        self._hooks = hooks
        self._ctx = ctx

    def check_input(self, state: TutorState) -> TutorState:
        # 입력 검사는 첫 노드이고 before_step 앞이다(순서 규칙)
        return {"safe_message": self._hooks.check_input(state["message"])}

    def _aux_call(self, model: AuxLLM, prompt: str, max_output_tokens: int) -> AuxReply:
        """보조 모델 호출. 답변 호출과 같은 순서로 하네스 예약과 정산을 거친다."""
        cfg = self._deps.config
        permit = self._hooks.before_model(estimate_input_tokens(prompt, cfg.token_margin), max_output_tokens)
        try:
            reply = model.complete(prompt=prompt, max_output_tokens=max_output_tokens)
        except BaseException as exc:
            self._hooks.fail_model(permit)
            if isinstance(exc, Exception):
                raise TutorModelError("auxiliary model call failed") from exc
            raise
        self._hooks.after_model(permit, reply.input_tokens, reply.output_tokens)
        return reply

    def plan(self, state: TutorState) -> TutorState:
        """발화를 작업으로 정리한다. 작업마다 검색 문장을 만들어 구어체와 복합 질문에서 놓치는 것을 줄인다."""
        planner = self._deps.rewriter
        if planner is None or not self._ctx.allowed_unit_ids:
            return {}
        self._hooks.before_step()
        question = state["safe_message"]
        context = PlanContext(question, self._deps.course_title, self._deps.unit_title, self._deps.history)
        prompt = build_plan_prompt(context, self._deps.config.plan_history_token_budget)
        reply = self._aux_call(planner, prompt, self._deps.config.rewrite_max_output_tokens)
        queries, guides = parse_plan(reply.text, question)
        return {"tasks": queries, "guides": guides}

    def _search(self, query: str, extra_queries: Sequence[str] = ()) -> list[Chunk]:
        # 하네스가 검증·고정한 인자로만 검색한다. 허용 단원 밖은 검색할 수 없다
        args = self._hooks.before_tool(SEARCH_TOOL_NAME, {"query": query, "course_id": self._ctx.course_id})
        # 다른 검색 문장이 있을 때만 넘긴다(extra_queries를 모르는 검색기도 그대로 쓸 수 있다)
        extra = {"extra_queries": tuple(extra_queries)} if extra_queries else {}
        return self._deps.retriever.search(
            query=str(args["query"]), course_id=str(args["course_id"]), unit_ids=list(args["unit_ids"]), **extra,
        )

    def _candidates(self, found: Sequence[Chunk], top_k: int, token_budget: int) -> list[Chunk]:
        cfg = self._deps.config
        if self._deps.reranker is not None:
            # 재정렬이 top_k개로 줄이므로 후보는 순서대로 모두 넘기고 토큰 예산은 재정렬 뒤에 적용한다
            pool = list(found) if cfg.keyword_search else [c for c in found if c["score"] >= cfg.min_score]
            return pool[: cfg.rerank_candidates]
        if cfg.keyword_search:
            return select_ranked_context(found, top_k=top_k, token_budget=token_budget)
        return select_context(found, top_k=top_k, min_score=cfg.min_score, token_budget=token_budget)

    def _share(self, count: int) -> tuple[int, int]:
        """작업이 여러 개일 때 작업 하나에 주는 청크 수와 근거 토큰."""
        cfg = self._deps.config
        return max(1, cfg.top_k // count), max(1, cfg.context_token_budget // count)

    def _aws_documents(self, question: str) -> list[Chunk]:
        """허용 단원의 AWS 공식 문서를 찾는다. 학습 자료와 예산이 따로이고 재정렬하지 않는다."""
        docs = self._deps.aws_documentation
        if docs is None or not docs.topics_for(question, self._ctx.course_id, sorted(self._ctx.allowed_unit_ids)):
            return []
        checked = self._hooks.before_tool(AWS_DOCUMENTATION_POLICY.name, {})
        topics = docs.topics_for(question, checked["course_id"], checked["unit_ids"])
        external = docs.search(topics, self._deps.registered_names)
        if not external:
            return []
        budget = self._deps.config.aws_context_token_budget
        external = external[:budget]
        per_page = budget // len(external)
        return [{**chunk, "text": truncate_tokens(chunk["text"], per_page)} for chunk in external]

    def _retrieve(self, state: TutorState) -> dict:
        self._hooks.before_step()
        if not self._ctx.allowed_unit_ids:
            return {"chunks": []}
        question = state["safe_message"]
        tasks = state.get("tasks") or []
        if len(tasks) < 2:
            # 작업이 하나면 원래 질문과 검색 문장을 함께 써서 찾는다
            cfg = self._deps.config
            found = self._search(question, [query for query in tasks if query != question])
            chunks = self._candidates(found, cfg.top_k, cfg.context_token_budget)
            return {"chunks": chunks, "external": self._aws_documents(question)}
        top_k, budget = self._share(len(tasks))
        chunks: list[Chunk] = []
        groups: list[list[str]] = []
        seen: set[str] = set()
        for query in tasks:
            found = self._search(query)
            # 재정렬 전의 후보는 작업끼리 겹쳐도 둔다. 먼저 빼면 앞 작업의 후보가 뒤 작업의 근거를 모두 가져간다
            if self._deps.reranker is None:
                found = [c for c in found if c["chunk_id"] not in seen]
            picked = self._candidates(found, top_k, budget)
            chunks += [c for c in picked if c["chunk_id"] not in seen]
            seen.update(c["chunk_id"] for c in picked)
            groups.append([c["chunk_id"] for c in picked])
        return {"chunks": chunks, "groups": groups, "external": self._aws_documents(question)}

    def _rank(self, question: str, chunks: Sequence[Chunk], top_k: int, token_budget: int) -> list[Chunk]:
        cfg = self._deps.config
        # 자료가 길어도 입력이 예산을 넘지 않게 뒤 후보부터 뺀다(차단하지 않는다)
        chunks = select_ranked_context(chunks, top_k=len(chunks), token_budget=cfg.rerank_input_token_budget)
        prompt = build_rerank_prompt(question, chunks, top_k)
        reply = self._aux_call(self._deps.reranker, prompt, cfg.rerank_max_output_tokens)
        order = parse_ranking(reply.text, len(chunks))
        # 응답을 읽을 수 없으면 검색 순서를 그대로 쓴다. 이미 쓴 토큰은 정산됐다
        ranked = chunks if order is None else [chunks[i] for i in order]
        return select_ranked_context(ranked, top_k=top_k, token_budget=token_budget)

    def _rerank(self, state: dict) -> dict:
        """검색 후보를 질문에 도움이 되는 순서로 다시 정렬한다. 도움이 되는 구절이 없다고 하면 근거 없음이다."""
        chunks = state.get("chunks") or []
        if self._deps.reranker is None or not chunks:
            return {}
        self._hooks.before_step()
        cfg = self._deps.config
        groups = state.get("groups")
        if not groups:
            question = state["safe_message"]
            # 앞 대화를 가리키는 질문("그건 언제 써?")은 그대로는 관련성을 판단할 수 없어 고쳐 쓴 문장을 함께 준다
            if (self._deps.history or _notices(state)) and state.get("tasks"):
                question = f"{question}\n{state['tasks'][0]}"
            return {"chunks": self._rank(question, chunks, cfg.top_k, cfg.context_token_budget)}
        # 작업마다 따로 정렬한다. 한 번에 정렬하면 한 작업의 근거가 모두 밀려날 수 있다
        by_id = {c["chunk_id"]: c for c in chunks}
        top_k, budget = self._share(len(groups))
        ranked: list[Chunk] = []
        ids: list[list[str]] = []
        used: set[str] = set()
        for query, group in zip(state["tasks"], groups, strict=True):
            candidates = [by_id[i] for i in group if i not in used]  # 앞 작업이 이미 고른 근거는 다시 넣지 않는다
            picked = self._rank(query, candidates, top_k, budget) if candidates else []
            used.update(c["chunk_id"] for c in picked)
            ranked += picked
            ids.append([c["chunk_id"] for c in picked])
        return {"chunks": ranked, "groups": ids}

    def execute(self, state: TutorState) -> TutorState:
        """plan이 정한 작업을 실행해 작업별 근거를 만든다. 인사·진도 안내만 하는 요청은 아무것도 찾지 않는다."""
        if state.get("guides") and not state.get("tasks") and not _doubted_out_of_scope(state):
            return {}
        with span("tutor.retrieve"):
            found = self._retrieve(state)
        with span("tutor.rerank"):
            found |= self._rerank({**state, **found})
        return {"results": _results(state, found), "external": found.get("external", [])}

    def compose(self, state: TutorState) -> TutorState:
        """작업 결과를 모아 답 하나를 만든다. 근거가 있을 때만 모델을 부른다. 안내 문구는 모델이 쓰지 않는다."""
        self._hooks.before_step()
        notices = _notices(state)
        doubted = _doubted_out_of_scope(state)
        results = state.get("results", [])
        chunks = [*(chunk for result in results for chunk in result["chunks"]), *state.get("external", [])]
        if state.get("guides") and not state.get("tasks") and not (doubted and chunks):
            answer = "\n".join(GUIDE_MESSAGES[reason] for reason in notices or state["guides"])
            return {"status": "answered", "answer": answer, "citations": []}
        # 교재 질문과 섞인 안내는 답 뒤에 붙인다. 범위 밖으로 봤지만 근거를 찾은 질문에는 붙이지 않는다
        if doubted:
            notices = []
        suffix = [MIXED_GUIDE_MESSAGES.get(reason, GUIDE_MESSAGES[reason]) for reason in notices]
        if not chunks:
            return {"status": "not_found", "answer": "\n\n".join([NOT_FOUND_MESSAGE, *suffix]), "citations": []}
        cfg = self._deps.config
        question = state["safe_message"]
        # 먼저 조립하고, 센 문자열을 그대로 모델에 보낸다
        situation = [f"모드: {'시험' if self._ctx.is_exam else '학습'}"]
        if self._deps.unit_title:
            situation.append(f"현재 단원: {self._deps.unit_title}")
        requests = []
        # 작업이 하나여도 앞 대화를 가리키거나 안내할 것이 섞였으면, 답할 것이 무엇인지 고쳐 쓴 문장으로 알린다
        if len(results) > 1 or (state.get("tasks") and (self._deps.history or notices)):
            requests = [(result["query"], result["chunks"]) for result in results]
        prompt = build_tutor_prompt(
            question, chunks, situation=situation, requests=requests,
            previous=fit_last_turn(self._deps.history, cfg.answer_history_token_budget),
        )
        permit = self._hooks.before_model(estimate_input_tokens(prompt, cfg.token_margin), cfg.max_output_tokens)
        try:
            reply = self._deps.llm.generate(
                prompt=prompt, question=question, chunks=chunks, max_output_tokens=cfg.max_output_tokens
            )
        except BaseException as exc:
            # 실패·취소 모두 예약한 호출을 정산한다. 사용량을 모르면 하네스가 이후 호출을 막는다
            self._hooks.fail_model(permit)
            if isinstance(exc, Exception):
                raise TutorModelError("model call failed") from exc
            raise  # 취소(KeyboardInterrupt, CancelledError 등)는 그대로 올린다
        self._hooks.after_model(permit, reply.input_tokens, reply.output_tokens)

        verified = verify_citations(reply.cited_chunk_ids, chunks)
        if not verified or not reply.answer.strip():
            # 근거를 대지 못하면 답으로 내보내지 않는다 (R-2)
            answer = "\n\n".join([NOT_FOUND_MESSAGE, *suffix])
            return {"status": "not_found", "answer": answer, "citations": [], "model": reply.model}
        return {
            "status": "answered",
            "answer": "\n\n".join([reply.answer, *suffix]),
            "citations": [_citation(c) for c in verified],
            "references": [_citation(c) for c in state.get("external", []) if c["chunk_id"] not in {v["chunk_id"] for v in verified}],
            "model": reply.model,
        }

    def check_output(self, state: TutorState) -> TutorState:
        self._hooks.before_step()
        # 고정 문구도 같은 출력 검사를 거친다. 이 검사를 통과해야만 답이 나간다
        return {"answer": self._hooks.check_output(state["answer"])}
