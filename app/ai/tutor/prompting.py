"""튜터 모델 입력 조립. 고정 지시문은 app/ai/prompts.py에 있고, 질문과 근거는 여기서 붙인다."""

import json
from collections.abc import Sequence

from app.ai.prompts import PLAN_PROMPT, RERANK_PROMPT, TUTOR_PROMPT, Prompt
from app.ai.tutor.ports import Chunk


def _chunk_lines(chunks: Sequence[Chunk]) -> list[str]:
    parts: list[str] = []
    for chunk in chunks:
        parts += [f"[{chunk['chunk_id']}] {chunk['title']}", chunk["text"], ""]
    return parts


def build_tutor_prompt(
    question: str, chunks: Sequence[Chunk], prompt: Prompt = TUTOR_PROMPT, *,
    situation: Sequence[str] = (), requests: Sequence[tuple[str, Sequence[Chunk]]] = (),
) -> str:
    """지시문 + [상황] + [질문] + [근거]. 근거마다 `[청크 ID] 문서 제목` 줄이 앞에 붙는다(모델이 인용할 때 쓰는 키).

    question은 하네스가 개인정보를 가린 safe_message여야 한다. prompt를 바꿔 끼워 다른 프롬프트를 시험할 수 있다.
    requests를 주면 근거를 요청별로 나눠 적고, 어느 요청에도 속하지 않는 chunks(외부 문서)는 [공통 근거]에 둔다.
    """
    parts = [prompt.text, ""]
    if situation:
        parts += ["[상황]", *situation, ""]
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


def build_plan_prompt(question: str, unit_title: str | None = None, prompt: Prompt = PLAN_PROMPT) -> str:
    """지시문 + 현재 단원 + 말. question은 하네스가 개인정보를 가린 safe_message여야 한다."""
    unit = f"[현재 단원] {unit_title}\n" if unit_title else ""
    return f"{prompt.text}\n\n{unit}[말] {question.strip()}\n"


def parse_plan(text: str, question: str) -> tuple[list[str], str | None]:
    """(검색 문장 목록, 안내 이유)를 돌려준다. 안내 이유는 모든 작업이 guide일 때만 있다.

    읽을 수 없거나 쓸 작업이 없으면 ([], None)이고, 호출한 쪽은 원래 질문 하나로 검색한다. 모르는 작업 종류는 버린다.
    """
    try:
        tasks = json.loads(text or "")["tasks"]
        if not isinstance(tasks, list):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        return [], None
    queries: list[str] = []
    reason = None
    for task in tasks:
        if not isinstance(task, dict):
            continue
        if task.get("type") == "concept_search":
            query = task.get("query")
            line = " ".join(query.split())[:MAX_QUERY_CHARS].strip() if isinstance(query, str) else ""
            line = line or question.strip()
            if line not in queries:
                queries.append(line)
        elif task.get("type") == "guide" and reason is None:
            reason = task.get("reason") if task.get("reason") in GUIDE_REASONS else "out_of_scope"
    return queries[:MAX_TASKS], None if queries else reason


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
