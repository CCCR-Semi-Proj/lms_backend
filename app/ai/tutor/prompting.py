"""튜터 모델 입력 조립. 고정 지시문은 app/ai/prompts.py에 있고, 질문과 근거는 여기서 붙인다."""

from collections.abc import Sequence

from app.ai.prompts import TUTOR_PROMPT, Prompt
from app.ai.tutor.ports import Chunk


def build_tutor_prompt(question: str, chunks: Sequence[Chunk], prompt: Prompt = TUTOR_PROMPT) -> str:
    """지시문 + [질문] + [근거]. 근거마다 `[청크 ID] 문서 제목` 줄이 앞에 붙는다(모델이 인용할 때 쓰는 키).

    question은 하네스가 개인정보를 가린 safe_message여야 한다. prompt를 바꿔 끼워 다른 프롬프트를 시험할 수 있다.
    """
    parts = [prompt.text, "", "[질문]", question.strip(), "", "[근거]"]
    for chunk in chunks:
        parts += [f"[{chunk['chunk_id']}] {chunk['title']}", chunk["text"], ""]
    return "\n".join(parts).rstrip() + "\n"
