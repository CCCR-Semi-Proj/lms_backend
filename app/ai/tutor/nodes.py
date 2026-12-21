"""튜터 그래프의 노드. 하네스 훅은 hooks.py가 정한 순서로만 부른다.

    check_input → (before_step → [before_tool] → before_model → after_model | fail_model)* → check_output

노드마다 요청 하나의 HarnessHooks를 쓰므로 노드는 요청마다 새로 만든다.
"""

import math
from collections.abc import Sequence

from app.ai.tokens import count_tokens, truncate_tokens
from app.ai.tutor.models import NOT_FOUND_MESSAGE, TutorDeps, TutorModelError
from app.ai.tutor.ports import Chunk
from app.ai.tutor.prompting import build_tutor_prompt
from app.ai.tutor.state import CitationDict, TutorState
from app.safety.harness.context import Feature, HarnessContext
from app.safety.harness.hooks import HarnessHooks, ToolPolicy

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
    return {
        "chunk_id": chunk["chunk_id"],
        "unit_id": chunk["unit_id"],
        "doc_id": chunk["doc_id"],
        "doc_version": chunk["doc_version"],
        "chunk_no": chunk["chunk_no"],
        "title": chunk["title"],
        "excerpt": chunk["text"][:_EXCERPT_CHARS],  # 모델이 쓴 글이 아니라 검색된 원문
        "score": chunk["score"],
    }


class TutorNodes:
    def __init__(self, deps: TutorDeps, hooks: HarnessHooks, ctx: HarnessContext) -> None:
        self._deps = deps
        self._hooks = hooks
        self._ctx = ctx

    def check_input(self, state: TutorState) -> TutorState:
        # 입력 검사는 첫 노드이고 before_step 앞이다(순서 규칙)
        return {"safe_message": self._hooks.check_input(state["message"])}

    def retrieve(self, state: TutorState) -> TutorState:
        self._hooks.before_step()
        if not self._ctx.allowed_unit_ids:
            return {"chunks": []}
        # 하네스가 검증·고정한 인자로만 검색한다. 허용 단원 밖은 검색할 수 없다
        args = self._hooks.before_tool(
            SEARCH_TOOL_NAME, {"query": state["safe_message"], "course_id": self._ctx.course_id}
        )
        found = self._deps.retriever.search(
            query=str(args["query"]), course_id=str(args["course_id"]), unit_ids=list(args["unit_ids"])
        )
        cfg = self._deps.config
        if cfg.keyword_search:
            chunks = select_ranked_context(found, top_k=cfg.top_k, token_budget=cfg.context_token_budget)
        else:
            chunks = select_context(found, top_k=cfg.top_k, min_score=cfg.min_score, token_budget=cfg.context_token_budget)
        return {"chunks": chunks}

    def route_after_retrieve(self, state: TutorState) -> str:
        return "generate" if state.get("chunks") else "not_found"

    def generate(self, state: TutorState) -> TutorState:
        self._hooks.before_step()
        cfg = self._deps.config
        chunks = state["chunks"]
        question = state["safe_message"]
        # 먼저 조립하고, 센 문자열을 그대로 모델에 보낸다
        prompt = build_tutor_prompt(question, chunks)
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
            return {"status": "not_found", "answer": NOT_FOUND_MESSAGE, "citations": [], "model": reply.model}
        return {
            "status": "answered",
            "answer": reply.answer,
            "citations": [_citation(c) for c in verified],
            "model": reply.model,
        }

    def not_found(self, state: TutorState) -> TutorState:
        self._hooks.before_step()
        return {"status": "not_found", "answer": NOT_FOUND_MESSAGE, "citations": []}

    def check_output(self, state: TutorState) -> TutorState:
        self._hooks.before_step()
        # 고정 문구도 같은 출력 검사를 거친다. 이 검사를 통과해야만 답이 나간다
        return {"answer": self._hooks.check_output(state["answer"])}
