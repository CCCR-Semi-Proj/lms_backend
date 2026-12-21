"""튜터 모델 입력 조립. 고정 지시문은 app/ai/prompts.py에 있고, 질문과 근거는 여기서 붙인다."""

import json
from collections.abc import Sequence

from app.ai.prompts import RERANK_PROMPT, REWRITE_PROMPT, TUTOR_PROMPT, Prompt
from app.ai.tutor.ports import Chunk


def build_tutor_prompt(question: str, chunks: Sequence[Chunk], prompt: Prompt = TUTOR_PROMPT) -> str:
    """지시문 + [질문] + [근거]. 근거마다 `[청크 ID] 문서 제목` 줄이 앞에 붙는다(모델이 인용할 때 쓰는 키).

    question은 하네스가 개인정보를 가린 safe_message여야 한다. prompt를 바꿔 끼워 다른 프롬프트를 시험할 수 있다.
    """
    parts = [prompt.text, "", "[질문]", question.strip(), "", "[근거]"]
    for chunk in chunks:
        parts += [f"[{chunk['chunk_id']}] {chunk['title']}", chunk["text"], ""]
    return "\n".join(parts).rstrip() + "\n"


MAX_REWRITE_CHARS = 300


def build_rewrite_prompt(question: str, prompt: Prompt = REWRITE_PROMPT) -> str:
    """지시문 + 말. question은 하네스가 개인정보를 가린 safe_message여야 한다."""
    return f"{prompt.text}\n\n말: {question.strip()}\n"


def clean_rewrite(text: str, question: str) -> str | None:
    """모델이 돌려준 검색 문장을 정리한다. 비었거나 질문과 같으면 None(원래 질문만 쓴다)."""
    line = " ".join((text or "").split())[:MAX_REWRITE_CHARS].strip().strip("\"'`")
    return line if line and line != question.strip() else None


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
