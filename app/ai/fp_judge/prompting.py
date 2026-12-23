"""오탐 판정 프롬프트 조립.

지시문은 app.ai.prompts.FP_JUDGE_PROMPT(고정 문자열, version 해시)이고, 분석 자료는 JSON으로 직렬화해 경계 표시 사이에만 둔다.
자료 안의 글은 문자열 값으로만 들어가므로 지시문 영역을 흉내 낼 수 없다.
"""

import json
from collections.abc import Mapping

from app.ai.prompts import FP_JUDGE_PROMPT
from app.ai.fp_judge.guard import DATA_BEGIN, DATA_END
from app.ai.fp_judge.schemas import MAX_EVIDENCE, MAX_RATIONALE_CHARS, Fact

# 지시문(app.ai.prompts)에 적힌 값과 코드의 검증 값이 어긋나지 않게 불러올 때 확인한다
assert DATA_BEGIN in FP_JUDGE_PROMPT.text and DATA_END in FP_JUDGE_PROMPT.text
assert f"최대 {MAX_EVIDENCE}개" in FP_JUDGE_PROMPT.text and f"{MAX_RATIONALE_CHARS}자 이내" in FP_JUDGE_PROMPT.text



def build_judge_prompt(facts: Mapping[str, Fact]) -> str:
    data = [{"id": fact.fact_id, "source": fact.source, "text": fact.text} for fact in facts.values()]
    return "\n".join([
        FP_JUDGE_PROMPT.text, "", DATA_BEGIN, json.dumps({"facts": data}, ensure_ascii=False, indent=1), DATA_END, "",
    ])
