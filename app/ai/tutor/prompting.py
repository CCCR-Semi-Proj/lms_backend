"""튜터 모델 입력 조립. 고정 지시문은 app/ai/prompts.py에 있고, 질문과 근거는 여기서 붙인다."""

import json
from collections.abc import Sequence

from app.ai.prompts import PLAN_PROMPT, RERANK_PROMPT, TUTOR_PROMPT, Prompt
from app.ai.tokens import count_tokens, truncate_tokens
from app.ai.tutor.models import PlanContext, PlanTurn
from app.ai.tutor.ports import Chunk
from app.ai.tutor.state import Task, TaskType


def _chunk_lines(chunks: Sequence[Chunk]) -> list[str]:
    parts: list[str] = []
    for chunk in chunks:
        parts += [f"[{chunk['chunk_id']}] {chunk['title']}", chunk["text"], ""]
    return parts


def build_tutor_prompt(
    question: str, chunks: Sequence[Chunk], prompt: Prompt = TUTOR_PROMPT, *,
    situation: Sequence[str] = (), requests: Sequence[tuple[str, Sequence[Chunk]]] = (),
    previous: tuple[str, str] | None = None,
) -> str:
    """지시문 + [상황] + [직전 대화] + [질문] + [근거]. 근거마다 `[청크 ID] 문서 제목` 줄이 앞에 붙는다(모델이 인용할 때 쓰는 키).

    question은 하네스가 개인정보를 가린 safe_message여야 한다. prompt를 바꿔 끼워 다른 프롬프트를 시험할 수 있다.
    requests를 주면 근거를 요청별로 나눠 적고, 어느 요청에도 속하지 않는 chunks(외부 문서)는 [공통 근거]에 둔다.
    """
    parts = [prompt.text, ""]
    if situation:
        parts += ["[상황]", *situation, ""]
    if previous:
        parts += ["[직전 대화]", f"질문: {previous[0]}", f"답변: {previous[1]}", ""]
    parts += ["[질문]", question.strip(), "", "[근거]"]
    if not requests:
        return "\n".join(parts + _chunk_lines(chunks)).rstrip() + "\n"
    grouped: set[str] = set()
    for number, (query, found) in enumerate(requests, start=1):
        parts += [f"[요청 {number}] {query}", *(_chunk_lines(found) if found else ["(근거 없음)", ""])]
        grouped.update(chunk["chunk_id"] for chunk in found)
    shared = [chunk for chunk in chunks if chunk["chunk_id"] not in grouped]
    if shared:
        parts += ["[공통 근거]", *_chunk_lines(shared)]
    return "\n".join(parts).rstrip() + "\n"


MAX_TASKS = 3
MAX_QUERY_CHARS = 300
GUIDE_REASONS = ("greeting", "progress", "out_of_scope")


MAX_HISTORY_TURNS = 3
HISTORY_QUESTION_TOKENS = 80
HISTORY_ANSWER_TOKENS = 150


def _one_line(text: str) -> str:
    """줄바꿈을 없애 지난 대화가 [말] 같은 구역 표시를 흉내 내지 못하게 한다."""
    return " ".join(text.split())


def fit_history(history: Sequence[PlanTurn], budget: int) -> list[tuple[str, str | None]]:
    """(질문, 답변) 목록을 예산에 맞춘다. 마지막 답변, 최신 질문, 이전 질문 순으로 채운다. 답변은 마지막 것만 넣는다."""
    recent = list(history)[-MAX_HISTORY_TURNS:]
    if not recent or budget <= 0:
        return []
    answer = truncate_tokens(_one_line(recent[-1].answer), min(HISTORY_ANSWER_TOKENS, budget // 2))
    left = budget - count_tokens(answer)
    fitted: list[tuple[str, str | None]] = []
    for turn in reversed(recent):
        question = truncate_tokens(_one_line(turn.question), HISTORY_QUESTION_TOKENS)
        cost = count_tokens(question)
        if not question or cost > left:
            break
        left -= cost
        fitted.append((question, None if fitted else answer or None))
    return fitted[::-1]


def fit_last_turn(history: Sequence[PlanTurn], budget: int) -> tuple[str, str] | None:
    """답변 모델에 줄 직전 (질문, 답변). 질문을 먼저 담고 남는 예산을 답변에 쓴다."""
    if not history or budget <= 0:
        return None
    question = truncate_tokens(_one_line(history[-1].question), min(HISTORY_QUESTION_TOKENS, budget))
    answer = truncate_tokens(_one_line(history[-1].answer), max(0, budget - count_tokens(question)))
    return (question, answer) if question and answer else None


def build_plan_prompt(context: PlanContext, history_budget: int, prompt: Prompt = PLAN_PROMPT) -> str:
    """지시문 + [과목] + [현재 단원] + [최근 대화] + [말]. 고정된 것을 앞에, 요청마다 바뀌는 것을 뒤에 둔다."""
    lines = [prompt.text, ""]
    if context.course_title:
        lines.append(f"[과목] {_one_line(context.course_title)}")
    if context.unit_title:
        lines.append(f"[현재 단원] {_one_line(context.unit_title)}")
    history = fit_history(context.history, history_budget)
    if history:
        lines.append("[최근 대화]")
        for number, (question, answer) in enumerate(history, start=1):
            lines.append(f"{number}. 질문: {question}")
            if answer:
                lines.append(f"   답변: {answer}")
    lines.append(f"[말] {context.question.strip()}")
    return "\n".join(lines) + "\n"


def parse_plan(text: str, question: str) -> list[Task]:
    """모델 응답을 작업 목록으로 바꾼다. 순서를 지키며 같은 검색 문장과 같은 안내 이유는 한 번만 둔다.

    읽을 수 없거나 쓸 작업이 없으면 []이고, 호출한 쪽은 원래 질문 하나로 검색한다. 모르는 작업 종류는 버린다.
    """
    try:
        items = json.loads(text or "")["tasks"]
        if not isinstance(items, list):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        return []
    wanted: list[tuple[TaskType, str]] = []
    searches = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "concept_search":
            query = item.get("query")
            line = " ".join(query.split())[:MAX_QUERY_CHARS].strip() if isinstance(query, str) else ""
            task = ("search", line or question.strip())
            if task not in wanted and searches < MAX_TASKS:
                wanted.append(task)
                searches += 1
        elif item.get("type") == "guide":
            reason = item.get("reason") if item.get("reason") in GUIDE_REASONS else "out_of_scope"
            task = (reason, question.strip())
            if task not in wanted:
                wanted.append(task)
    return [{"id": f"t{number}", "type": kind, "query": query} for number, (kind, query) in enumerate(wanted, start=1)]


def build_rerank_prompt(question: str, chunks: Sequence[Chunk], top_k: int, prompt: Prompt = RERANK_PROMPT) -> str:
    """지시문 + [조건] + [질문] + [구절]. 구절은 1번부터 번호를 붙이고, 모델은 번호만 돌려준다."""
    parts = [prompt.text, "", "[조건]", f"최대 {top_k}개", "", "[질문]", question.strip(), "", "[구절]"]
    parts += [f"[{i}] {chunk['text']}" for i, chunk in enumerate(chunks, start=1)]
    return "\n".join(parts) + "\n"


def parse_ranking(text: str, size: int) -> list[int] | None:
    """{"ranked": [번호, ...]}를 읽어 0부터 시작하는 위치 목록으로 바꾼다. 범위 밖 번호와 중복은 버린다.

    형식이 틀리면 None이다(호출한 쪽이 검색 순서를 그대로 쓴다). 빈 목록은 "도움이 되는 구절 없음"이다.
    """
    try:
        ranked = json.loads(text or "")["ranked"]
        if not isinstance(ranked, list):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        return None
    order: list[int] = []
    for item in ranked:
        if isinstance(item, bool) or not isinstance(item, int):
            continue
        position = item - 1
        if 0 <= position < size and position not in order:
            order.append(position)
    return order
